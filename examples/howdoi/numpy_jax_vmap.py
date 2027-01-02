"""How do I use NumPy or JAX arrays, and jit-compile my code?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html
(source: docs/howdoi/numpy_jax.md). GENERATED from that page; edit the page, not this file.
"""

# --- vmap and the stack ---

import numpy as np
import jax
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,)).to_jax()
norms = jax.vmap(lambda d: t3t.TuckerTensorTrain(*d).norm())(xs.data)
print(norms.shape, np.allclose(norms, xs.norm()))

uxs, s_masks = ut3.from_t3(xs)

def norm_of_one(supercores, masks):  # one element of the stack, as raw arrays
    return ut3.norm(ut3.UT3Supercores(*supercores, uxs.shape), ut3.UT3Masks(*masks))

unorms = jax.vmap(norm_of_one, in_axes=1)(uxs.supercores, s_masks.data)
print(unorms.shape, np.allclose(unorms, ut3.norm(uxs, s_masks), rtol=1e-5))

x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
frame = t3t.MANIFOLD.base_point(x).frame
us = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))  # four vectors at one frame
norms = jax.vmap(lambda vd: t3t.MANIFOLD.norm(t3t.T3Tangent(frame, vd)))(us.coordinates)
print(norms.shape, np.allclose(norms, t3t.MANIFOLD.norm(us), rtol=1e-5))

p, masks = ut3.MANIFOLD.base_point(*ut3.from_t3(x))
uus = ut3.MANIFOLD.randn(p.frame, masks, (4,))
unorms = jax.vmap(lambda vd: ut3.MANIFOLD.norm(ut3.UT3TangentSupercores(p.frame, vd), masks), in_axes=1)(uus.coordinates)
print(unorms.shape, np.allclose(unorms, ut3.MANIFOLD.norm(uus, masks), rtol=1e-5))
