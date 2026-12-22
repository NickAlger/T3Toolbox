"""How do I use NumPy or JAX arrays, and jit-compile my code?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html
(source: docs/howdoi/numpy_jax.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors under jit ---

import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).to_jax()

traces = []

@jax.jit
def step(p, u):
    traces.append(1)
    return t3t.MANIFOLD.retract(p, 0.1 * u)

for _ in range(3):
    p = t3t.MANIFOLD.base_point(x)  # a new frame each step
    x = step(p, t3t.MANIFOLD.randn(p.frame))
print(len(traces), x.tucker_ranks, x.tt_ranks)

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
traces = []

@jax.jit
def ustep(p, u):
    traces.append(1)
    return t3t.MANIFOLD.retract(p, 0.1 * u)

for _ in range(3):
    p = t3t.MANIFOLD.base_point(ux)
    ux = ustep(p, t3t.MANIFOLD.randn(p.frame))
print(len(traces), ux.tucker_ranks, ux.tt_ranks)

# --- Safe mode is off under jit ---

u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).to_jax()   # another point
w = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(y).frame)
try:
    t3t.MANIFOLD.inner(u, w)
except ValueError:
    print('eager: ValueError')

wrong = jax.jit(t3t.MANIFOLD.inner)(u, w)
print('jit:', bool(np.isclose(wrong, np.sum(u.to_dense() * w.to_dense()), rtol=1e-3)))
