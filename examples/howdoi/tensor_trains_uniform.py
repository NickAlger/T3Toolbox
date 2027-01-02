"""How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tensor_trains.html
(source: docs/howdoi/tensor_trains.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
T = np.einsum('aib,bjc,ckd->ijk', *tt)

ux, masks = ut3.from_t3(t3t.TuckerTensorTrain.from_tensor_train(tt))
print(masks.tt_ranks, np.allclose(ut3.to_dense(ux, masks), T))

tt_again = ut3.to_t3(ux, masks).to_tensor_train()
print([G.shape for G in tt_again])

uxs, s_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
tts = t3t.TuckerTensorTrain.stack(ut3.to_t3(uxs, s_masks)).to_tensor_train()
print([G.shape for G in tts])
print(np.allclose(np.einsum('...aib,...bjc,...ckd->...ijk', *tts), ut3.to_dense(uxs, s_masks)))
