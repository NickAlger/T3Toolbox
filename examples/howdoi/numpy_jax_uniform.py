"""How do I use NumPy or JAX arrays, and jit-compile my code?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html
(source: docs/howdoi/numpy_jax.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform objects under jit ---

import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ux = t3t.UniformTuckerTensorTrain.from_t3(x).to_jax()
print(ux.contains_jax, type(ux.masks.data[0]).__name__)

traces = []

@jax.jit
def double_and_round(ux):
    traces.append(1)
    z, _, _ = ux.direct_sum(ux).squash_tails().t3svd(max_tucker_ranks=2, max_tt_ranks=2)
    return z

z = double_and_round(ux)
print(z.tucker_ranks, z.tt_ranks)

ux_again = t3t.UniformTuckerTensorTrain.from_t3(x).to_jax()  # a new object, the same ranks
double_and_round(ux_again)
print(len(traces))

x3 = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 4, 2), (1, 2, 2, 1))
ux3 = t3t.UniformTuckerTensorTrain.from_t3(x3, N=12, n=5, r=3).to_jax()  # the padded sizes of ux
print(ux3.tt_supercore.shape == ux.tt_supercore.shape)
double_and_round(ux3)
print(len(traces))

double_and_round(t3t.UniformTuckerTensorTrain.stack((ux, ux3)))
n = len(traces)
double_and_round(t3t.UniformTuckerTensorTrain.stack((2.0 * ux, ux3)))
print(len(traces) == n)  # new values: no recompile
double_and_round(t3t.UniformTuckerTensorTrain.stack((ux3, ux)))
print(len(traces) == n + 1)  # the ranks assigned the other way: compiled again

# --- One program for every set of ranks ---

import t3toolbox.uniform as ut3

traces = []

@jax.jit
def round_to_2(x, masks):
    traces.append(1)
    y, y_masks, _, _ = ut3.t3svd(x, masks, max_tucker_ranks=2, max_tt_ranks=2)
    return y, y_masks

for ranks in (((3, 5, 2), (1, 3, 2, 1)), ((2, 4, 4), (1, 2, 3, 1))):
    x4, masks4 = ut3.randn((10, 11, 12), *ranks)
    y4, y4_masks = round_to_2(x4.widened(n=5, r=3), masks4.widened(n=5, r=3))
    print(y4_masks.tucker_ranks, len(traces))
