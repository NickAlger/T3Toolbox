"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
ux_wide = t3t.UniformTuckerTensorTrain.from_t3(x, n=7, r=5)  # the same tensor, padded wider
print(ux)
print(ux_wide)

print(np.allclose(ux_wide.to_dense(), X))
print(ux.widened(r=5).allclose(ux_wide), ux.corewise_equal(ux_wide))
print(np.isclose(ux.direct_sum(-ux_wide).norm(), 0.0))

try:
    ux.allclose(x)
except TypeError:
    print('ux.allclose(x) raises TypeError')
print(ux.to_t3().allclose(x), ux.allclose(t3t.UniformTuckerTensorTrain.from_t3(x)))
