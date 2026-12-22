"""How do I fix a shape or rank error?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/errors.html
(source: docs/howdoi/errors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Different shapes or stack shapes ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 13), (2, 3, 2), (1, 2, 2, 1))
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))

for expr in ['x + y', 'x + x.to_dense().T', 'x * x.to_dense().T', 'xs + x']:
    try:
        eval(expr)
    except ValueError as e:
        print(expr, '->', 'ValueError:', e)

x4 = t3t.TuckerTensorTrain.stack((x, x, x, x))
print((xs + x4).stack_shape)

# --- Stack T3s of different ranks ---

s = x + x
print(s.ranks)
try:
    t3t.TuckerTensorTrain.stack((x, s))
except ValueError:
    print('stack raises ValueError')

s_rounded, _, _ = s.t3svd(rtol=1e-10)
print(s_rounded.ranks)
print(t3t.TuckerTensorTrain.stack((x, s_rounded)).stack_shape)

y2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
y2_padded = y2.resize(y2.shape, x.tucker_ranks, x.tt_ranks)
print(y2_padded.allclose(y2), t3t.TuckerTensorTrain.stack((x, y2_padded)).stack_shape)
