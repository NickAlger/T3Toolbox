"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(np.allclose(ux.reverse().to_dense(), X.transpose(2, 1, 0)))

us = ux.segment(1, 3)
print(us.tt_ranks)
w = t3t.UniformTuckerTensorTrain.concatenate([ux.segment(0, 1), us])
print(w.allclose(ux))

uxs = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,)))
uss = uxs.segment(1, 3)
print(uss.stack_shape, uss.tt_ranks[:, 0])
