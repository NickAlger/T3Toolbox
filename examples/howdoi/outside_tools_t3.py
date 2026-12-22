"""How do I hand a T3 or a tangent vector to an outside tool?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/outside_tools.html
(source: docs/howdoi/outside_tools.md). GENERATED from that page; edit the page, not this file.
"""

# --- Flat vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results

v = x.to_vector()
print(v.shape, x.data_size)
print(np.array_equal(v, np.concatenate([c.ravel() for c in x.tucker_cores + x.tt_cores])))

x_again = t3t.TuckerTensorTrain.from_vector(v, x.shape, x.tucker_ranks, x.tt_ranks)
print(x_again.corewise_equal(x))  # the same cores, exactly

# --- The dot product of two vectors is not the inner product ---

print(np.isclose(x.to_vector() @ y.to_vector(), np.sum(X * Y)))  # coordinates: not the tensors
print(np.isclose(x.inner(y), np.sum(X * Y)))

tucker, tt = x.data
z = t3t.TuckerTensorTrain((2 * tucker[0],) + tucker[1:], (tt[0], tt[1] / 2, tt[2]))
print(np.allclose(z.to_dense(), X), np.allclose(z.to_vector(), v))

# --- Stacked T3s ---

xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
vs = xs.to_vector()
print(vs.shape, xs.data_size)

xs_again = t3t.TuckerTensorTrain.from_vector(vs, xs.shape, xs.tucker_ranks, xs.tt_ranks, stack_shape=(4,))
print(xs_again.corewise_equal(xs))

wrong = t3t.TuckerTensorTrain.from_vector(vs, xs.shape, xs.tucker_ranks, xs.tt_ranks)  # no error
print(wrong.stack_shape, wrong.corewise_equal(xs.unstack()[0]))

rows = np.concatenate([c.reshape(4, -1) for c in xs.tucker_cores + xs.tt_cores], axis=1)
print(rows.shape, np.array_equal(rows[1], xs.unstack()[1].to_vector()))
