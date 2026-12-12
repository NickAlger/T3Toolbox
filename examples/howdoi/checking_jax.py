"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Float32 and jax ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((8, 9, 10, 11), (4, 5, 5, 4), (1, 4, 6, 4, 1))
y = t3t.TuckerTensorTrain.randn((8, 9, 10, 11), (3, 3, 3, 3), (1, 3, 3, 3, 1))
s = x + y  # the float64 reference

z, _, _ = (x.to_jax() + y.to_jax()).t3svd()  # the float32 result to check
print(z.allclose(s.to_jax()))                # float32 distance: fails

z64 = t3t.TuckerTensorTrain(*(tuple(np.asarray(c, np.float64) for c in cores) for cores in z.data))
print(z64.allclose(s, rtol=1e-4))            # float64 distance: the true error, about 2e-6
print((z64 - s).norm() / s.norm() < 1e-5)

frame = t3t.MANIFOLD.base_point(x.to_jax()).frame
print(frame.is_orthogonal(), frame.is_orthogonal(atol=1e-5))
