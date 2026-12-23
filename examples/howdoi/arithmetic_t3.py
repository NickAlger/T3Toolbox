"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results

# --- Add, subtract and scale ---

z = x + y
print(z.tucker_ranks, z.tt_ranks)        # the ranks add
print(np.allclose(z.to_dense(), X + Y))  # the tensors add

w = 2.5 * x - y / 4
print(w.tucker_ranks, w.tt_ranks)
print(np.allclose(w.to_dense(), 2.5 * X - Y / 4))

c = x + 1.5
print(c.tucker_ranks, c.tt_ranks)
print(np.allclose(c.to_dense(), X + 1.5))

# --- Multiply elementwise ---

p = x * y
print(p.tucker_ranks, p.tt_ranks)
print(np.allclose(p.to_dense(), X * Y))

q = x.t3m(y, max_tucker_ranks=4, max_tt_ranks=3)
print(q.tucker_ranks, q.tt_ranks)
print(f'relative error {(q - p).norm() / p.norm():.2f}')

# --- Inner products, norms and distances ---

print(np.isclose(x.inner(y), np.sum(X * Y)))              # inner product
print(np.isclose(x.norm(), np.linalg.norm(X)))            # norm
print(np.isclose((x - y).norm(), np.linalg.norm(X - Y)))  # distance

print(x.allclose(x + 0.0 * y), x.allclose(y))

# --- Keep the ranks down ---

z = x + y
z_exact, _, _ = z.t3svd()
print(z.tt_ranks, '->', z_exact.tt_ranks)
print(np.allclose(z_exact.to_dense(), X + Y))

z_capped, _, _ = z.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(z_capped.tucker_ranks, z_capped.tt_ranks)
print(f'relative error {(z_capped - z).norm() / z.norm():.2f}')

d = x + x
print(d.t3svd()[0].tucker_ranks, d.t3svd(rtol=1e-10)[0].tucker_ranks)

# --- What raises ---

for expr in ['x / y', 'x ** 2', 'x == y']:
    try:
        eval(expr)
    except TypeError:
        print(expr, 'raises TypeError')

total = sum([y, y], x)  # x + y + y
print(np.allclose(total.to_dense(), X + 2 * Y))
print(total.tt_ranks, sum([x, y, y]).tt_ranks)
