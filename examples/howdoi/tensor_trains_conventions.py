"""How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tensor_trains.html
(source: docs/howdoi/tensor_trains.md). GENERATED from that page; edit the page, not this file.
"""

# --- Conventions ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
T = np.einsum('aib,bjc,ckd->ijk', *tt)  # the tensor this train represents

x = t3t.TuckerTensorTrain.from_tensor_train(tt)
print(x.shape, x.tt_ranks)
print(np.allclose(x.to_dense(), T))

A = [np.random.randn(10, 3), np.random.randn(11, 4), np.random.randn(12, 2)]  # N x n factors
core_tt = [np.random.randn(1, 3, 2), np.random.randn(2, 4, 2), np.random.randn(2, 2, 1)]
T = np.einsum('aib,bjc,ckd,xi,yj,zk->xyz', *core_tt, *A)

y = t3t.TuckerTensorTrain(tuple(a.T for a in A), core_tt)  # transposed: right
print(np.allclose(y.to_dense(), T))

try:
    t3t.TuckerTensorTrain(tuple(A), core_tt)  # not transposed: wrong
except ValueError as e:
    print('ValueError:', str(e).splitlines()[-1])

S = np.random.randn(3, 3)  # a square factor for mode 0
z_right = t3t.TuckerTensorTrain((S.T, A[1].T, A[2].T), core_tt)
z_wrong = t3t.TuckerTensorTrain((S, A[1].T, A[2].T), core_tt)
print(z_wrong.allclose(z_right))  # no error, but not the same tensor

wide = [np.random.randn(2, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 4)]
w = t3t.TuckerTensorTrain.from_tensor_train(wide)
print(w.tt_ranks, np.allclose(w.to_dense(), np.einsum('aib,bjc,ckd->ijk', *wide)))

w1 = w.squash_tails()
print(w1.tt_ranks, w1.allclose(w))

ring = [np.random.randn(2, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 2)]
R = np.einsum('aib,bjc,cka->ijk', *ring)  # trace over the boundary index a
print(np.allclose(t3t.TuckerTensorTrain.from_tensor_train(ring).to_dense(), R))

terms = [t3t.TuckerTensorTrain.from_tensor_train([ring[0][a:a + 1], *ring[1:-1], ring[-1][:, :, a:a + 1]])
         for a in range(ring[0].shape[0])]
r = sum(terms[1:], terms[0])
r, _, _ = r.t3svd()  # remove the rank the sum made redundant
print(r.ranks, np.allclose(r.to_dense(), R))

print(x.reverse().shape, np.allclose(x.reverse().to_dense(), x.to_dense().transpose(2, 1, 0)))
