"""How do I use NumPy or JAX arrays, and jit-compile my code?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html
(source: docs/howdoi/numpy_jax.md). GENERATED from that page; edit the page, not this file.
"""

# --- vmap and the stack ---

import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,)).to_jax()
norms = jax.vmap(lambda d: t3t.TuckerTensorTrain(*d).norm())(xs.data)
print(norms.shape, np.allclose(norms, xs.norm()))

uxs = t3t.UniformTuckerTensorTrain.from_t3(xs)
try:
    jax.vmap(lambda ux: ux.norm(), in_axes=1)(uxs)
except Exception:
    print('vmap over a uniform stack fails')
print(uxs.norm().shape)

x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
frame = t3t.MANIFOLD.base_point(x).frame
us = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))  # four vectors at one frame
norms = jax.vmap(lambda vd: t3t.MANIFOLD.norm(t3t.T3Tangent(frame, vd)))(us.coordinates)
print(norms.shape, np.allclose(norms, t3t.MANIFOLD.norm(us), rtol=1e-5))

uframe = t3t.MANIFOLD.base_point(t3t.UniformTuckerTensorTrain.from_t3(x)).frame
uus = t3t.MANIFOLD.randn(uframe, tangent_stack_shape=(4,))
unorms = jax.vmap(lambda vd: t3t.MANIFOLD.norm(t3t.UT3Tangent(uframe, vd)), in_axes=1)(uus.coordinates)
print(unorms.shape, np.allclose(unorms, t3t.MANIFOLD.norm(uus), rtol=1e-5))
