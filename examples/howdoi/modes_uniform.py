"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.uniform_tucker_tensor_train import UT3Masks

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(np.allclose(ux.reverse().to_dense(), X.transpose(2, 1, 0)))

us = t3t.UniformTuckerTensorTrain.from_t3(ux.to_t3().segment(1, 3), squash_tails=False)
print(us.tt_ranks)
w = t3t.TuckerTensorTrain.concatenate([x.segment(0, 1), us.to_t3()])
print(w.allclose(x))

uxs = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,)))
tk, tt, shape, (tkm, ttm) = uxs.data
uss = t3t.UniformTuckerTensorTrain(tk[1:3], tt[1:3], shape[1:3], UT3Masks(tkm[1:3], ttm[1:4]))
print(uss.stack_shape, uss.tt_ranks[:, 0])
