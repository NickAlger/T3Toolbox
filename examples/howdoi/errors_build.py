"""How do I fix a shape or rank error?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/errors.html
(source: docs/howdoi/errors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Build a T3 from cores ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
tucker_cores = [np.random.randn(3, 10), np.random.randn(5, 11), np.random.randn(2, 12)]  # (n, N)
tt_cores = [np.random.randn(1, 3, 3), np.random.randn(3, 5, 2), np.random.randn(2, 2, 1)]  # (r, n, r)
x = t3t.TuckerTensorTrain(tucker_cores, tt_cores)
print(x)

# --- Tucker cores the wrong way round ---

A = [B.T for B in tucker_cores]  # factor matrices, (N, n)
try:
    t3t.TuckerTensorTrain(A, tt_cores)
except ValueError as e:
    print('ValueError:', e)

x = t3t.TuckerTensorTrain([a.T for a in A], tt_cores)  # transpose back

# --- TT ranks that do not match ---

bad = [tt_cores[0], np.random.randn(4, 5, 2), tt_cores[2]]
try:
    t3t.TuckerTensorTrain(tucker_cores, bad)
except ValueError as e:
    print('ValueError:', e)

# --- End cores with two axes ---

first, last = tt_cores[0][0], tt_cores[2][..., 0]  # shapes (3, 3) and (2, 2)
try:
    t3t.TuckerTensorTrain(tucker_cores, [first, tt_cores[1], last])
except ValueError as e:
    print('ValueError:', e)

y = t3t.TuckerTensorTrain(tucker_cores, [first[np.newaxis], tt_cores[1], last[..., np.newaxis]])
print(y.tt_ranks, y.allclose(x))

# --- Other constructor errors ---

for tucker, tt in [(tucker_cores, tt_cores[:2]),
                   ([np.random.randn(4, 3, 10)] + tucker_cores[1:], tt_cores),
                   (tt_cores, tucker_cores)]:
    try:
        t3t.TuckerTensorTrain(tucker, tt)
    except ValueError as e:
        print('ValueError:', e)

# --- Ranks for a constructor ---

for tucker_ranks, tt_ranks in [((3, 5, 2), (3, 2, 1)), ((3, 5), (1, 3, 2, 1))]:
    try:
        t3t.TuckerTensorTrain.zeros((10, 11, 12), tucker_ranks, tt_ranks)
    except ValueError as e:
        print('ValueError:', e)

for tucker_ranks, tt_ranks in [((3, 5, 2), (3, 2, 1)), ((1, 3, 2, 1), (3, 5, 2))]:
    try:
        t3t.TuckerTensorTrain.randn((10, 11, 12), tucker_ranks, tt_ranks)
    except IndexError as e:
        print('IndexError:', e)

w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5), (1, 3, 2, 1))  # a Tucker rank missing
print(w.shape, w.ranks)

for call in ['t3t.TuckerTensorTrain.randn((10, 11, 12), 3, (1, 3, 3, 1))',
             't3t.TuckerTensorTrain.randn((10, 11, 12), (3, 3, 3), (1, 3, 3, 1), stack_shape=4)']:
    try:
        eval(call)
    except TypeError as e:
        print('TypeError:', e)

z = t3t.TuckerTensorTrain.randn((10, 11, 12), (3,) * 3, (1, 3, 3, 1), stack_shape=(4,))
print(z.ranks, z.stack_shape)
