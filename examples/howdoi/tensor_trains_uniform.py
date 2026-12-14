"""How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tensor_trains.html
(source: docs/howdoi/tensor_trains.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
T = np.einsum('aib,bjc,ckd->ijk', *tt)

ux = t3t.UniformTuckerTensorTrain.from_t3(t3t.TuckerTensorTrain.from_tensor_train(tt))
print(ux.tt_ranks, np.allclose(ux.to_dense(), T))

tt_again = ux.to_t3().to_tensor_train()
print([G.shape for G in tt_again])

uxs = t3t.UniformTuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
tts = t3t.TuckerTensorTrain.stack(uxs.to_t3()).to_tensor_train()
print([G.shape for G in tts])
print(np.allclose(np.einsum('...aib,...bjc,...ckd->...ijk', *tts), uxs.to_dense()))
