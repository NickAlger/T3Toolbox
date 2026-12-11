"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform frames ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.uniform_frame_variations_format import ufv_aligned_padded_frame

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
n, r = (4, 6, 3), (1, 4, 3, 1)
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
ux0 = t3t.UniformTuckerTensorTrain.from_t3(x.resize(x.shape, n, r))
uhint = t3t.UniformTuckerTensorTrain.from_t3(y - x)

UF, split = t3t.UT3Frame.padded(ux, n, r)
print(UF, split, UF.is_orthogonal())

UFa, movements = ufv_aligned_padded_frame(ux, n, r, uhint)
print(UFa)
print(t3t.UNIFORM_MANIFOLD.frame(ux0))
print(UFa.is_orthogonal(), np.allclose(UFa.to_ut3().to_dense(), ux0.to_dense()))

captured = lambda frame: float(t3t.UNIFORM_MANIFOLD.norm(t3t.UNIFORM_MANIFOLD.project_ambient(frame, uhint)))
print(captured(UFa) > 1.5 * captured(UF))

UF1, movement = t3t.UNIFORM_MANIFOLD.project_ambient(UF, uhint).align_padded(split)
print(UF1.is_orthogonal(), float(movement) > 0.1)

from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths

uw = t3t.UniformTuckerTensorTrain.from_t3(x, n=8, r=6)
uw0 = t3t.UniformTuckerTensorTrain.from_t3(x.resize(x.shape, n, r), n=8, r=6)
print(t3t.UNIFORM_MANIFOLD.frame(uw0))
print(ufv_aligned_padded_frame(uw, n, r, uhint)[0])  # the default: narrower
print(ufv_aligned_padded_frame(uw, n, r, uhint, level_widths=ufv_frame_widths(uw0.N, uw0.n, uw0.r))[0])
