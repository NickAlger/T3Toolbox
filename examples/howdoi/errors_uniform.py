"""How do I fix a shape or rank error?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/errors.html
(source: docs/howdoi/errors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged and uniform together ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ux = t3t.UniformTuckerTensorTrain.from_t3(x)

for expr in ['ux + x', 'ux.inner(x)', 'ux.allclose(x)', 'ux * x']:
    try:
        eval(expr)
    except (AttributeError, ValueError) as e:
        print(expr, '->', type(e).__name__ + ':', e)

z = x + ux
print(z.ranks)  # one more in every rank, as for x + 1.5
try:
    z.to_dense()
except TypeError:
    print('z.to_dense() raises TypeError')

try:
    t3t.MANIFOLD.project_ambient(t3t.MANIFOLD.base_point(ux).frame, x)  # a uniform frame, a ragged T3
except TypeError as e:
    print('TypeError:', e)

print(np.allclose((ux + t3t.UniformTuckerTensorTrain.from_t3(x)).to_dense(), 2 * x.to_dense()))
print(np.allclose((x + ux.to_t3()).to_dense(), 2 * x.to_dense()))
print(t3t.MANIFOLD.base_point(ux).frame)

# --- Different padded sizes ---

y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
uy = t3t.UniformTuckerTensorTrain.from_t3(y)
uz = t3t.UniformTuckerTensorTrain.from_t3(y, N=16)
print(ux, uy, uz, sep='\n')

try:
    ux + uz
except ValueError as e:
    print('ValueError:', e)
try:
    t3t.UniformTuckerTensorTrain.stack((ux, uy))
except ValueError as e:
    print('ValueError:', e)

uy = t3t.UniformTuckerTensorTrain.from_t3(y, N=ux.N, n=ux.n, r=ux.r)
print(t3t.UniformTuckerTensorTrain.stack((ux, uy)))

try:
    t3t.UniformTuckerTensorTrain.from_t3(x, n=3)  # x has a Tucker rank 5
except ValueError as e:
    print('ValueError:', e)
