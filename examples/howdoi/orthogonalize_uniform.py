"""How do I orthogonalize a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/orthogonalize.html
(source: docs/howdoi/orthogonalize.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux, masks = ut3.from_t3(x)

down, down_masks = ut3.down_orthogonalize_tucker_cores(ux, masks)
ul, l_masks = ut3.left_orthogonalize_tt_cores(down, down_masks)
ur, r_masks = ut3.right_orthogonalize_tt_cores(down, down_masks)
print(ut3.is_left_orthogonal(ul, l_masks), ut3.is_right_orthogonal(ur, r_masks))
print(np.allclose(ut3.to_dense(ul, l_masks), X))
print(np.isclose(np.linalg.norm(ut3.apply_masks(ul, l_masks).tt_supercore[-1]), np.linalg.norm(X)),
      np.isclose(np.linalg.norm(ut3.apply_masks(ur, r_masks).tt_supercore[0]), np.linalg.norm(X)))

us, s_masks, _, _ = ut3.t3svd(ux, masks)
print(ut3.is_left_orthogonal(us, s_masks))

w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 6, 6, 1))
uw, w_masks = ut3.from_t3(w)
uwl, wl_masks = ut3.left_orthogonalize_tt_cores(*ut3.down_orthogonalize_tucker_cores(uw, w_masks))
print(uwl)
print(w_masks.tt_ranks, wl_masks.tt_ranks, np.allclose(ut3.to_dense(uwl, wl_masks), w.to_dense()))

p = ut3.to_t3basepoint(*ut3.orthogonal_representations(ux, masks))
print(np.isclose(np.linalg.norm(p.tt_centers[1]), np.linalg.norm(X)),
      np.isclose(np.linalg.norm(p.tucker_centers[1]), np.linalg.norm(X)))
X_1 = np.moveaxis(X, 1, 0).reshape(11, -1)
ss = np.linalg.svd(p.tucker_centers[1], compute_uv=False)
print(np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]))
