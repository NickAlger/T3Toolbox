"""How do I orthogonalize a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/orthogonalize.html
(source: docs/howdoi/orthogonalize.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux = t3t.UniformTuckerTensorTrain.from_t3(x)

ul = ux.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
ur = ux.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()
print(ul.is_left_orthogonal(), ur.is_right_orthogonal(), np.allclose(ul.to_dense(), X))
print(np.isclose(np.linalg.norm(ul.apply_masks().tt_supercore[-1]), np.linalg.norm(X)),
      np.isclose(np.linalg.norm(ur.apply_masks().tt_supercore[0]), np.linalg.norm(X)))

print(ux.t3svd()[0].is_left_orthogonal())

w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 6, 6, 1))
uw = t3t.UniformTuckerTensorTrain.from_t3(w)
uwl = uw.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
print(uwl)
print(uw.tt_ranks, uwl.tt_ranks, np.allclose(uwl.to_dense(), w.to_dense()))

p = t3t.ut3_orthogonal_representations(ux).to_t3basepoint()
print(np.isclose(np.linalg.norm(p.tt_centers[1]), np.linalg.norm(X)),
      np.isclose(np.linalg.norm(p.tucker_centers[1]), np.linalg.norm(X)))
X_1 = np.moveaxis(X, 1, 0).reshape(11, -1)
ss = np.linalg.svd(p.tucker_centers[1], compute_uv=False)
print(np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]))
