"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2, 3))
XS = xs.to_dense()  # dense copy, used only to check the results

print(xs.stack_shape, xs.tucker_ranks, xs.tt_ranks)
print([B.shape for B in xs.tucker_cores])
print([G.shape for G in xs.tt_cores])
print(XS.shape)

# --- Stack and unstack ---

xx = xs.unstack()
print(len(xx), len(xx[0]), xx[1][2].stack_shape)
print(np.allclose(xx[1][2].to_dense(), XS[1, 2]))

ys = t3t.TuckerTensorTrain.stack(xx)
print(ys.stack_shape, np.allclose(ys.to_dense(), XS))

try:
    xs[1, 2]
except TypeError:
    print('xs[1, 2] raises TypeError')

a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
b = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ab = t3t.TuckerTensorTrain.stack((a, b))
print(ab.stack_shape, np.allclose(ab.to_dense()[1], b.to_dense()))

c = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 5, 2), (1, 3, 2, 1))  # other Tucker ranks
try:
    t3t.TuckerTensorTrain.stack((a, c))
except ValueError:
    print('stack raises ValueError')

c_padded = c.resize(c.shape, a.tucker_ranks, a.tt_ranks)
ac = t3t.TuckerTensorTrain.stack((a, c_padded))
print(ac.tucker_ranks, np.allclose(ac.to_dense()[1], c.to_dense()))

# --- Slices and reshapes ---

row = t3t.TuckerTensorTrain(tuple(B[1] for B in xs.tucker_cores),
                            tuple(G[1] for G in xs.tt_cores))
print(row.stack_shape, np.allclose(row.to_dense(), XS[1]))

flat = t3t.TuckerTensorTrain(tuple(B.reshape((6,) + B.shape[2:]) for B in xs.tucker_cores),
                             tuple(G.reshape((6,) + G.shape[2:]) for G in xs.tt_cores))
print(flat.stack_shape, np.allclose(flat.to_dense(), XS.reshape(6, 10, 11, 12)))

# --- Operations act on each element ---

print(xs.norm().shape, xs.inner(2 * xs).shape)
print(np.allclose(xs.norm(), np.linalg.norm(XS.reshape(2, 3, -1), axis=-1)))

same = xs.allclose(2 * xs - xs)
print(same.shape, bool(same.all()))

# --- Sum over the stack ---

s0 = xs.sum_stack(axis=0)
print(s0.stack_shape, s0.tucker_ranks, s0.tt_ranks)
print(np.allclose(s0.to_dense(), XS.sum(axis=0)))

s = xs.sum_stack()
print(s.stack_shape, s.tucker_ranks, s.tt_ranks)
print(np.allclose(s.to_dense(), XS.sum(axis=(0, 1))))

print(np.allclose(xs.sum_stack_corewise().to_dense(), XS.sum(axis=(0, 1))))
