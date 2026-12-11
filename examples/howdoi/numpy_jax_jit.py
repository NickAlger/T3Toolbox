"""How do I use NumPy or JAX arrays, and jit-compile my code?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html
(source: docs/howdoi/numpy_jax.md). GENERATED from that page; edit the page, not this file.
"""

# --- Jit-compile a function ---

import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).to_jax()
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)).to_jax()

traces = []

@jax.jit
def sum_and_round(x, y):
    traces.append(1)  # runs only while tracing
    z, _, _ = (x + y).t3svd(max_tucker_ranks=3, max_tt_ranks=3)
    return z

z = sum_and_round(x, y)
print(type(z).__name__, z.tucker_ranks, z.tt_ranks)
z_eager, _, _ = (x + y).t3svd(max_tucker_ranks=3, max_tt_ranks=3)  # the same, without jit
print(np.allclose(z.to_dense(), z_eager.to_dense()))

# --- What recompiles ---

sum_and_round(2.0 * x, y)
print(len(traces))  # new values: still one compilation

x2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 5, 2), (1, 2, 2, 1), use_jax=True)
sum_and_round(x2, y)
print(len(traces))  # new ranks: compiled again

n = len(traces)
np.random.seed(0)
x64 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # numpy float64
y64 = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
zn = sum_and_round(x64, y64)
print(zn.contains_jax, zn.tucker_cores[0].dtype, len(traces) == n)

# --- Rank caps and tolerances ---

def round_to(x, r):
    return x.t3svd(max_tt_ranks=r)[0]

round_jit = jax.jit(round_to, static_argnames='r')
print(round_jit(x, r=2).tt_ranks)

try:
    jax.jit(round_to)(x, 2)  # the cap traced, not static
except TypeError as e:
    print('TypeError:', e)

try:
    jax.jit(lambda x: x.t3svd(rtol=1e-2)[0])(x + y)
except jax.errors.ConcretizationTypeError:
    print('t3svd with a tolerance cannot be jitted')

z_tol, _, _ = (x + y).t3svd(rtol=1e-2)  # eager
r = z_tol.tt_ranks
print(r, round_jit(x + y, r=r).tt_ranks)

# --- Timing ---

import time
from t3toolbox.backend.base.common import tree_block_until_ready

start = time.perf_counter()
z = sum_and_round(x, y)
tree_block_until_ready(z)
elapsed = time.perf_counter() - start
