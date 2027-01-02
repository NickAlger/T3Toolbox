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

import t3toolbox.uniform as ut3

traces = []

@jax.jit
def ustep(p, u, masks):
    traces.append(1)
    return ut3.MANIFOLD.retract(p, 0.1 * u, masks)

for ranks in (((3, 5, 2), (1, 3, 2, 1)), ((2, 4, 2), (1, 2, 2, 1))):
    ux, x_masks = ut3.randn((10, 11, 12), *ranks, use_jax=True)
    ux, x_masks = ux.widened(n=5, r=3), x_masks.widened(n=5, r=3)
    for _ in range(3):
        p, masks = ut3.MANIFOLD.base_point(ux, x_masks)
        ux, x_masks = ustep(p, ut3.MANIFOLD.randn(p.frame, masks), masks)
    print(len(traces), x_masks.tucker_ranks, x_masks.tt_ranks)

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
