"""How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tensor_trains.html
(source: docs/howdoi/tensor_trains.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
T = np.einsum('aib,bjc,ckd->ijk', *tt)

x = t3t.TuckerTensorTrain.from_tensor_train(tt)
print(x.ranks, x.has_minimal_ranks())

x, _, _ = x.t3svd()
print(x.ranks, x.has_minimal_ranks(), np.allclose(x.to_dense(), T))

tt_again = x.to_tensor_train()
print([G.shape for G in tt_again])
print(np.allclose(np.einsum('aib,bjc,ckd->ijk', *tt_again), T))

tts = [np.random.randn(4, *G.shape) for G in tt]  # four tensor trains
xs = t3t.TuckerTensorTrain.from_tensor_train(tts)
print(xs.stack_shape, [G.shape for G in xs.to_tensor_train()])

# --- Round a tensor train ---

s = x + x
print(s.tt_ranks)

s_lossless, _, _ = s.t3svd()
s_rounded, _, _ = s.t3svd(rtol=1e-10)
print(s_lossless.tt_ranks, s_rounded.tt_ranks)
print([G.shape for G in s_rounded.to_tensor_train()], np.allclose(s_rounded.to_dense(), 2 * T))

# --- From and to a Tucker decomposition ---

A = [np.random.randn(10, 3), np.random.randn(11, 4), np.random.randn(12, 2)]  # N x n factors
C = np.random.randn(3, 4, 2)
T = np.einsum('abc,ia,jb,kc->ijk', C, *A)

c, _, _ = t3t.TuckerTensorTrain.t3svd_dense(C)
y = t3t.TuckerTensorTrain(tuple(a.T for a in A), c.to_tensor_train())
print(y.ranks, np.allclose(y.to_dense(), T))

A_again = [B.T for B in y.tucker_cores]
C_again = t3t.TuckerTensorTrain.from_tensor_train(y.tt_cores).to_dense()
print(C_again.shape, np.allclose(np.einsum('abc,ia,jb,kc->ijk', C_again, *A_again), T))
