"""How do I hand a T3 or a tangent vector to an outside tool?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/outside_tools.html
(source: docs/howdoi/outside_tools.md). GENERATED from that page; edit the page, not this file.
"""

# --- Pytrees for jax ---

import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
gx = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # stands in for a gradient

leaves = jax.tree_util.tree_leaves(x)
print([leaf.shape for leaf in leaves])

x_new = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, x, gx)
print(type(x_new).__name__, np.allclose(x_new.to_vector(), x.to_vector() - 0.1 * gx.to_vector()))

g1 = t3t.TuckerTensorTrain.randn((10, 11, 12), (1, 5, 2), (1, 3, 2, 1))  # first Tucker rank 1
print(jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, x, g1).tucker_ranks)  # no error

from jax.flatten_util import ravel_pytree

flat, unravel = ravel_pytree(x)
print(flat.dtype, np.allclose(flat, x.to_vector()), type(unravel(flat)).__name__)

# --- Tangent vectors: the frame is a leaf ---

frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)
gu = t3t.MANIFOLD.randn(frame)  # stands in for a gradient
print(len(jax.tree_util.tree_leaves(u)), len(jax.tree_util.tree_leaves(u.coordinates)))

moved = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, u, gu)
print(bool(moved.frame.allclose(frame)))

step = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, u.coordinates, gu.coordinates)
u_new = t3t.T3Tangent(frame, step)
print(np.allclose(u_new.to_dense(), u.to_dense() - 0.1 * gu.to_dense()), u_new.is_gauged())

# --- Uniform objects: the masks are static ---

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
ugx = t3t.UniformTuckerTensorTrain.from_t3(gx)
print([leaf.shape for leaf in jax.tree_util.tree_leaves(ux)])

ux_new = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, ux, ugx)
print(type(ux_new).__name__, np.allclose(ux_new.to_dense(), x_new.to_dense()))

# --- Raw data ---

bad = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, ux.data, ugx.data)
print(bad[2])  # the shape (10, 11, 12), stepped

good = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, ux.data[:2], ugx.data[:2]) + ux.data[2:]
print(good[2], np.allclose(t3t.UniformTuckerTensorTrain(*good[:3], ux.masks).to_dense(), x_new.to_dense()))

from t3toolbox.backend.base.common import partition_static, rebuild_static

leaves, skeleton = partition_static(ux.data)
gleaves, _ = partition_static(ugx.data)
print([leaf.shape for leaf in leaves])

stepped = rebuild_static(jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, leaves, gleaves), skeleton)
print(stepped[2], np.allclose(t3t.UniformTuckerTensorTrain(*stepped[:3], ux.masks).to_dense(), x_new.to_dense()))
