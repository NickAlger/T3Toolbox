"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Check against the dense tensor ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

B0, B1, B2 = x.tucker_cores
G0, G1, G2 = x.tt_cores
X = np.einsum('ai,bj,ck,xay,ybz,zcw->ijk', B0, B1, B2, G0, G1, G2)  # x and w are the boundary ranks, 1
print(X.shape, np.allclose(x.to_dense(), X))

Y = y.to_dense()
z, _, _ = (x + y).t3svd()  # the result to check

def relerr(A, B):  # relative error of A against the reference B
    return np.linalg.norm(A - B) / np.linalg.norm(B)

print(relerr(z.to_dense(), X + Y) < 1e-12)

# --- Relative and absolute tolerances ---

tiny = 1e-12 * x
print(np.allclose(tiny.to_dense(), 1e-12 * Y))  # two different tensors pass
print(relerr(tiny.to_dense(), 1e-12 * Y) < 1e-12)

# --- When the dense tensor is too large ---

w = x + 1e-6 * y  # a result that should be close to x
print(np.isclose((w - x).norm(), 1e-6 * np.linalg.norm(Y)))
print(f'relative distance {(w - x).norm() / x.norm():.0e}')

w = x + 1e-9 * y
exact = 1e-9 * np.linalg.norm(Y)
expanded = np.sqrt(abs(w.norm()**2 - 2 * w.inner(x) + x.norm()**2))
print(f'difference first: {(w - x).norm() / exact:.2f} times the true distance')
print('through inner products: off by more than 2x', not np.isclose(expanded, exact, rtol=0.5))

# --- Compare two T3s ---

s = x + y
z, _, _ = s.t3svd()  # the same tensor, other cores and ranks
print(z.allclose(s), z.corewise_equal(s))
print(x.allclose(y), x.corewise_equal(x))
print(x.allclose(x + 1e-6 * y), x.allclose(x + 1e-6 * y, rtol=1e-4))  # default rtol is 1e-9

try:
    x == y
except TypeError as e:
    print('TypeError:', str(e).split(':')[0])
try:
    {x}
except TypeError as e:
    print('TypeError:', e)
print(x == x)
