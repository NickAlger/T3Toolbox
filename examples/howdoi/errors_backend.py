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
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])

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
frame = t3t.MANIFOLD.base_point(point).frame.data
v = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(other).frame).coordinates
print(fv_operations.fv_coordinate_shapes(frame)[0])
print(tuple(V.shape for V in v[0]))

try:
    t3t.T3Tangent(t3t.T3Frame(*frame), v)
except ValueError as e:
    print('ValueError:', e)

import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3

cores, shape, masks = t3_to_ut3(point.data)
print(ut3.UT3Supercores(*cores, shape), ut3.UT3Masks(*masks))
try:
    ut3.UT3Supercores(cores[0][:, :4], cores[1], shape)  # Tucker padding cut to 4
except ValueError as e:
    print('ValueError:', e)
