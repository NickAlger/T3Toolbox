"""How do I use NumPy or JAX arrays, and jit-compile my code?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html
(source: docs/howdoi/numpy_jax.md). GENERATED from that page; edit the page, not this file.
"""

# --- One program for every set of ranks ---

import numpy as np
import jax
import t3toolbox.uniform as ut3

np.random.seed(0)
x, x_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
y, y_masks = ut3.randn((10, 11, 12), (2, 4, 4), (1, 2, 3, 1), use_jax=True)  # other ranks
y, y_masks = y.widened(n=5), y_masks.widened(n=5)                            # at the padded sizes of x
print((x.n, x.r), (y.n, y.r))

traces = []

@jax.jit
def round_to_2(x, masks):
    traces.append(1)  # runs only while jax compiles
    z, z_masks, _, _ = ut3.t3svd(x, masks, max_tucker_ranks=2, max_tt_ranks=2)
    return z, z_masks

for a, masks in ((x, x_masks), (y, y_masks)):
    z, z_masks = round_to_2(a, masks)
    print(z_masks.tucker_ranks, z_masks.tt_ranks, len(traces))

round_to_2(x.widened(n=8, r=6), x_masks.widened(n=8, r=6))
print(len(traces))

# --- What needs the values of the masks ---

try:
    jax.jit(ut3.to_t3)(x, x_masks)
except TypeError:
    print('to_t3 under jit raises TypeError')

z, z_masks = round_to_2(x, x_masks)                            # compiled
more = z_masks.augmented((3, 3, 2), (1, 2, 2, 1))              # between two calls: larger ranks, the same padded sizes
z2, z2_masks = round_to_2(ut3.apply_masks(z, z_masks), more)   # compiled, and not again
print(more.tucker_ranks, len(traces))

# --- Masks as constants ---

traces_static = []

def norm(x, masks):
    traces_static.append(1)
    return ut3.norm(x, masks)

norm_jit = jax.jit(norm, static_argnames='masks')
norm_jit(x, masks=x_masks)
norm_jit(x, masks=ut3.UT3Masks(*(m.copy() for m in x_masks.data)))  # the same ranks, built again
print(len(traces_static))
norm_jit(y, masks=y_masks)                                          # other ranks
print(len(traces_static))

# --- Rank caps as data ---

traces_caps = []

@jax.jit
def round_to(x, masks, max_tt_ranks):
    traces_caps.append(1)
    z, z_masks, _, _ = ut3.t3svd(x, masks, max_tt_ranks=max_tt_ranks)
    return z, z_masks

for caps in ([1, 1, 1, 1], [1, 2, 2, 1], [1, 3, 2, 1]):
    print(round_to(x, x_masks, np.array(caps))[1].tt_ranks, len(traces_caps))

# --- Gradients ---

g = jax.grad(lambda x, masks: ut3.norm(x, masks) ** 2)(x, x_masks)
print(type(g).__name__, g.tt_supercore.shape == x.tt_supercore.shape)
