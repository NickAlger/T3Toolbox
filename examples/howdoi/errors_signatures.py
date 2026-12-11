"""How do I fix a shape or rank error?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/errors.html
(source: docs/howdoi/errors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Read the shape comment in a signature ---

import inspect
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_conversions

np.random.seed(0)
tt = [np.random.randn(10, 1, 3), np.random.randn(11, 3, 2), np.random.randn(12, 2, 1)]
try:
    t3t.TuckerTensorTrain.from_tensor_train(tt)
except ValueError as e:
    print('ValueError:', e)

source = inspect.getsource(t3_conversions.t3_from_tensor_train)
print(source[:source.index('"""')])

x = t3t.TuckerTensorTrain.from_tensor_train([G.transpose(1, 0, 2) for G in tt])
print(x.shape, x.tt_ranks)
