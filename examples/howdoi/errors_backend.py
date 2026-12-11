"""How do I fix a shape or rank error?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/errors.html
(source: docs/howdoi/errors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: raw data ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_conversions, t3_operations

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data  # (tucker_cores, tt_cores)
bad = (tuple(B.T for B in x[0]), x[1])
try:
    t3_conversions.t3_to_dense(bad)
except ValueError:
    print('t3_to_dense raises ValueError (from numpy)')

try:
    t3t.TuckerTensorTrain(*bad)
except ValueError as e:
    print('ValueError:', e)

expected = t3_operations.t3_core_shapes((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
actual = (tuple(B.shape for B in bad[0]), tuple(G.shape for G in bad[1]))
print(expected[0])
print(actual[0])

from t3toolbox.backend.algebra import fv_operations

point = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
other = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
frame = t3t.MANIFOLD.frame(point).data
v = t3t.MANIFOLD.randn(t3t.MANIFOLD.frame(other)).variations.data
print(fv_operations.fv_variation_shapes(frame)[0])
print(tuple(V.shape for V in v[0]))

try:
    t3t.T3Tangent(t3t.T3Frame(*frame), t3t.T3Variations(*v))
except ValueError as e:
    print('ValueError:', e)

from t3toolbox.uniform_tucker_tensor_train import UT3Masks

ux = t3t.UniformTuckerTensorTrain.from_t3(point).data
print(t3t.UniformTuckerTensorTrain(*ux[:3], UT3Masks(*ux[3])))
try:
    t3t.UniformTuckerTensorTrain(ux[0][:, :4], ux[1], ux[2], UT3Masks(*ux[3]))  # Tucker padding cut to 4
except ValueError as e:
    print('ValueError:', e)
