# How do I do arithmetic with Tucker tensor trains?

[← All "How do I ...?" pages](index.md)

Use Python's operators (two uniform T3s are added with [`direct_sum`](#uniform-tucker-tensor-trains)). `+`, `-`, `*`, `/`, `inner` and `norm` act on the **tensor** a Tucker
tensor train (T3) represents, never on its cores, and they are exact. Exactness costs rank: a sum
adds the ranks and a product multiplies them, so round with `t3svd` when they grow. (To add or
scale the cores themselves, entry by entry, use the [`corewise`](#t3toolbox.backend.base.corewise) module. That
is arithmetic on coordinates, and [it does not add the tensors](#corewise-arithmetic-is-not-tensor-arithmetic).)

The two tables below give every operation in every layer, and each column is run as a complete
program in the section its heading links to.

- **Ragged**: `x`, `y`, `u`, `v` are objects.
- **Uniform**: they are padded arrays, `masks` says which of their slots are real (for `u` and `v`, those of the frame), and `ut3` is `t3toolbox.uniform`.
- **Backend**: `x`, `y`, `u`, `v`, `frame` are the raw arrays the objects hold (`.data`), and the
  operations are plain functions. On the uniform backend `x` and `frame` are the supercores alone, and `shape`
  and the masks are arguments of their own.

**Tucker tensor trains**

| To compute | [Ragged](#tucker-tensor-trains) | [Uniform](#uniform-tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|---|
| Sum (ranks add) | [`x + y`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__add__) | [`x.direct_sum(y)`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.direct_sum), [`masks.direct_sum(y_masks)`](#t3toolbox.uniform.masks.UT3Masks.direct_sum) | [`t3_add(x, y)`](#t3toolbox.backend.algebra.t3_linalg.t3_add) | [`ut3_direct_sum`](#t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum) of the supercores, [`ut3_direct_sum_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_direct_sum_masks) of the masks |
| Difference (ranks add) | [`x - y`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__sub__) | `x.direct_sum(-y)`, with the same masks | `t3_add(x, t3_scale(y, -1.0))` | the same, with [`ut3_scale(y, -1.0)`](#t3toolbox.backend.algebra.ut3_linalg.ut3_scale) for `y` |
| Scalar multiple (ranks unchanged) | [`2.5 * x`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__mul__), [`x / 4`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__truediv__), [`-x`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__neg__) | `2.5 * x`, `x / 4`, `-x`; the masks stay | [`t3_scale(x, 2.5)`](#t3toolbox.backend.algebra.t3_linalg.t3_scale) | [`ut3_scale(x, 2.5)`](#t3toolbox.backend.algebra.ut3_linalg.ut3_scale) |
| Shift by a number (each rank + 1) | [`x + 1.5` or `1.5 + x`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__add__) | none | [`t3_plus_scalar(x, 1.5)`](#t3toolbox.backend.algebra.t3_linalg.t3_plus_scalar) | none |
| Elementwise product (ranks multiply) | [`x * y`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__mul__) | [`x.elementwise_product(y)`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.elementwise_product), [`masks.kronecker(y_masks)`](#t3toolbox.uniform.masks.UT3Masks.kronecker) | [`t3_mult(x, y)`](#t3toolbox.backend.algebra.t3_linalg.t3_mult) | [`ut3_mult`](#t3toolbox.backend.algebra.ut3_linalg.ut3_mult) of the supercores, [`ut3_kronecker_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_kronecker_masks) of the masks |
| Elementwise product, truncated | [`x.t3m(y, ...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3m) | none | [`t3m_inplace_fused(x, y, ...)`](#t3toolbox.backend.algebra.t3_linalg.t3m_inplace_fused) | none |
| Inner product | [`x.inner(y)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.inner) | [`ut3.inner(x, y, masks, y_masks)`](#t3toolbox.uniform.tucker_tensor_train.inner) | [`t3_inner_product(x, y)`](#t3toolbox.backend.algebra.t3_linalg.t3_inner_product) | [`ut3_inner(ut3_apply_masks(x, shape, masks), ut3_apply_masks(y, shape, y_masks), shape)`](#t3toolbox.backend.algebra.ut3_linalg.ut3_inner) |
| Norm | [`x.norm()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm) | [`ut3.norm(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.norm) | [`t3_norm(x)`](#t3toolbox.backend.algebra.t3_linalg.t3_norm) | [`ut3_norm(ut3_apply_masks(x, shape, masks), shape)`](#t3toolbox.backend.algebra.ut3_linalg.ut3_norm) |
| The same tensor at lower ranks | [`x.t3svd(...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) | [`ut3.t3svd(x, masks, ...)`](#t3toolbox.uniform.tucker_tensor_train.t3svd) | [`t3svd(x, ...)`](#t3toolbox.backend.algebra.t3_svd.t3svd) | [`ut3svd(x, shape, masks, ...)`](#t3toolbox.backend.algebra.ut3_svd.ut3svd) |

**Tangent vectors**

| To compute | [Ragged](#tangent-vectors) | [Uniform](#uniform-tangent-vectors) | [Ragged backend](#ragged-coordinates) | [Uniform backend](#uniform-coordinates) |
|---|---|---|---|---|
| Sum, difference | [`u + v`](#t3toolbox.tangent_vectors.T3Tangent.__add__), [`u - v`](#t3toolbox.tangent_vectors.T3Tangent.__sub__) | [`ut3.tangent_add(u, v, masks)`](#t3toolbox.uniform.tangent_vectors.tangent_add), `ut3.tangent_add(u, -v, masks)` | [`corewise_add(u, v)`](#t3toolbox.backend.base.corewise.corewise_add), [`corewise_sub(u, v)`](#t3toolbox.backend.base.corewise.corewise_sub) | `(u[0] + v[0], u[1] + v[1])` |
| Scalar multiple | [`2.5 * u`](#t3toolbox.tangent_vectors.T3Tangent.__mul__) | `2.5 * u` | [`corewise_scale(u, 2.5)`](#t3toolbox.backend.base.corewise.corewise_scale) | `(2.5 * u[0], 2.5 * u[1])` |
| Inner product (backend: of gauged coordinates) | [`MANIFOLD.inner(u, v)`](#t3toolbox.manifold.ManifoldGeometry.inner) | [`ut3.MANIFOLD.inner(u, v, masks)`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.inner) | [`corewise_dot(u, v)`](#t3toolbox.backend.base.corewise.corewise_dot) | [`utv_corewise_inner(u, v, shape, masks, 0)`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner), with `masks = ufv_coordinate_masks(frame_masks)` |
| Norm (backend: of gauged coordinates) | [`MANIFOLD.norm(u)`](#t3toolbox.manifold.ManifoldGeometry.norm) | [`ut3.MANIFOLD.norm(u, masks)`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.norm) | [`corewise_norm(u)`](#t3toolbox.backend.base.corewise.corewise_norm) | `utv_corewise_inner(u, u, shape, masks, 0) ** 0.5` |
| Gauge a vector | [`g.gauged()`](#t3toolbox.tangent_vectors.T3Tangent.gauged) | [`ut3.gauged(g, masks)`](#t3toolbox.uniform.tangent_vectors.gauged) | [`tv_oblique_gauge_projection(frame, g)`](#t3toolbox.backend.algebra.tv_operations.tv_oblique_gauge_projection) | [`utv_oblique_gauge_projection(frame, g, shape, frame_masks)`](#t3toolbox.backend.algebra.utv_operations.utv_oblique_gauge_projection) |
| Convert to a T3 | [`u.to_t3()`](#t3toolbox.tangent_vectors.T3Tangent.to_t3) | [`ut3.tangent_to_ut3(u, masks)`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3) | [`tv_to_t3(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) | [`utv_to_ut3(frame, u)`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3) |

The sections build up from the simplest case: [Tucker tensor trains](#tucker-tensor-trains), then
[stacked](#stacked-tucker-tensor-trains) and [uniform](#uniform-tucker-tensor-trains) T3s, then
[tangent vectors](#tangent-vectors), then the backend for
[T3s](#backend-tucker-tensor-trains) and for [tangent vectors](#backend-tangent-vectors).

## Tucker tensor trains

Complete program: [arithmetic_t3.py](../../examples/howdoi/arithmetic_t3.py)

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results
```

### Add, subtract and scale

[`+`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__add__) and
[`-`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__sub__) add the ranks:

```python
z = x + y
print(z.tucker_ranks, z.tt_ranks)        # the ranks add
print(np.allclose(z.to_dense(), X + Y))  # the tensors add
```

```text
(5, 8, 4) (1, 5, 4, 1)
True
```

Scaling by a number, with [`*`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__mul__),
[`/`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__truediv__) or unary
[`-`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__neg__), leaves the ranks alone:

```python
w = 2.5 * x - y / 4
print(w.tucker_ranks, w.tt_ranks)
print(np.allclose(w.to_dense(), 2.5 * X - Y / 4))
```

```text
(5, 8, 4) (1, 5, 4, 1)
True
```

Adding a number adds a constant tensor, which costs one in every rank. The number goes on the
right:

```python
c = x + 1.5
print(c.tucker_ranks, c.tt_ranks)
print(np.allclose(c.to_dense(), X + 1.5))
```

```text
(4, 6, 3) (1, 4, 3, 1)
True
```

### Multiply elementwise

[`x * y`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__mul__) is the elementwise (Hadamard)
product, computed exactly. The ranks multiply:

```python
p = x * y
print(p.tucker_ranks, p.tt_ranks)
print(np.allclose(p.to_dense(), X * Y))
```

```text
(6, 15, 4) (1, 6, 4, 1)
True
```

Products outgrow their ranks quickly, so
[`t3m`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3m) multiplies and truncates in one
pass, never forming the full-rank product:

```python
q = x.t3m(y, max_tucker_ranks=4, max_tt_ranks=3)
print(q.tucker_ranks, q.tt_ranks)
print(f'relative error {(q - p).norm() / p.norm():.2f}')
```

```text
(4, 4, 3) (1, 3, 3, 1)
relative error 0.12
```

[Choosing a `t3m` method](../t3m_methods.md) compares the three algorithms behind it.

### Inner products, norms and distances

[`inner`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.inner) and
[`norm`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm) are the Hilbert-Schmidt inner
product and the Frobenius norm of the represented tensors:

```python
print(np.isclose(x.inner(y), np.sum(X * Y)))              # inner product
print(np.isclose(x.norm(), np.linalg.norm(X)))            # norm
print(np.isclose((x - y).norm(), np.linalg.norm(X - Y)))  # distance
```

```text
True
True
True
```

To test whether two T3s represent the same tensor, use
[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose). It compares tensors, so
the ranks may differ:

```python
print(x.allclose(x + 0.0 * y), x.allclose(y))
```

```text
True False
```

### Keep the ranks down

[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) returns the rounded T3 and its
singular values. With no arguments it is lossless: it removes only the rank that the shapes of the
cores prove redundant.

```python
z = x + y
z_exact, _, _ = z.t3svd()
print(z.tt_ranks, '->', z_exact.tt_ranks)
print(np.allclose(z_exact.to_dense(), X + Y))
```

```text
(1, 5, 4, 1) -> (1, 5, 4, 1)
True
```

Cap the ranks, or give a tolerance, to approximate:

```python
z_capped, _, _ = z.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(z_capped.tucker_ranks, z_capped.tt_ranks)
print(f'relative error {(z_capped - z).norm() / z.norm():.2f}')
```

```text
(4, 4, 3) (1, 3, 3, 1)
relative error 0.07
```

Rank that is redundant only numerically needs a tolerance. `x + x` is `2 * x`, but its cores do
not say so:

```python
d = x + x
print(d.t3svd()[0].tucker_ranks, d.t3svd(rtol=1e-10)[0].tucker_ranks)
```

```text
(6, 10, 4) (3, 5, 2)
```

[How do I round a Tucker tensor train with t3svd?](rounding.md) covers rounding in full: choosing ranks from
the singular values, error bounds, and every layer.

### What raises

There is no T3 divided by a T3 (the elementwise reciprocal of a low-rank tensor is not low rank),
no power, and no `==` ([use `allclose` or `corewise_equal`](checking.md#compare-two-t3s)). The builtin
`sum` starts from the number 0, which adds 1 to every rank; give it a T3 to start from:

```python
for expr in ['x / y', 'x ** 2', 'x == y']:
    try:
        eval(expr)
    except TypeError:
        print(expr, 'raises TypeError')

total = sum([y, y], x)  # x + y + y
print(np.allclose(total.to_dense(), X + 2 * Y))
print(total.tt_ranks, sum([x, y, y]).tt_ranks)
```

```text
x / y raises TypeError
x ** 2 raises TypeError
x == y raises TypeError
True
(1, 7, 6, 1) (1, 8, 7, 1)
```

## Stacked Tucker tensor trains

Complete program: [arithmetic_stacked.py](../../examples/howdoi/arithmetic_stacked.py)

A stacked T3 holds a batch of T3s with the same shape and ranks in one object. Every operation
above acts on each element of the stack separately, and `inner` and `norm` return one number per
element:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
ys = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1), stack_shape=(4,))
XS, YS = xs.to_dense(), ys.to_dense()  # dense, shape (4, 10, 11, 12)

zs = 2 * xs - ys
print(zs.stack_shape, zs.tucker_ranks, zs.tt_ranks)
print(np.allclose(zs.to_dense(), 2 * XS - YS))
print(xs.inner(ys).shape, xs.norm().shape)
print(np.allclose(xs.inner(ys), np.einsum('sijk,sijk->s', XS, YS)))
```

```text
(4,) (5, 8, 4) (1, 5, 4, 1)
True
(4,) (4,)
True
```

The two stack shapes must be equal. They do not broadcast:

```python
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))  # not stacked
try:
    xs + y
except ValueError as e:
    print('ValueError:', e)
```

```text
ValueError: TuckerTensorTrain.__add__: other.tucker_cores[0] and self.tucker_cores[0] disagree on the number of axes of C.
    other.tucker_cores[0]  has shape (2, 10)     so the number of axes of C = 0   [len=d, elm_shape=C+(n_other[i], N[i])]
    self.tucker_cores[0]   has shape (4, 3, 10)  so the number of axes of C = 1   [len=d, elm_shape=C+(n[i], N[i])]
```

To add the elements of a stack to each other, use
[`sum_stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum_stack). It is a sum of four
tensors, so the ranks grow fourfold, all but the two boundary TT ranks
([boundary legs](../boundary_legs.md)):

```python
total = xs.sum_stack()
print(total.stack_shape, total.tucker_ranks, total.tt_ranks)
print(np.allclose(total.to_dense(), XS.sum(axis=0)))
```

```text
() (12, 20, 8) (1, 12, 8, 1)
True
```

[How do I work with stacked objects?](stacking.md) shows how to make, split and join stacks.

## Uniform Tucker tensor trains

Complete program: [arithmetic_uniform.py](../../examples/howdoi/arithmetic_uniform.py)

A uniform T3 pads the cores to one size and stacks them into two arrays, for `jit` and GPUs. Its [masks](#t3toolbox.uniform.masks.UT3Masks) say which slots are real, and stand beside
the arrays. What mixes slots takes both: [`ut3.inner`](#t3toolbox.uniform.tucker_tensor_train.inner), [`ut3.norm`](#t3toolbox.uniform.tucker_tensor_train.norm). A scalar multiple leaves the masks as they are.
A sum is a [`direct_sum`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.direct_sum) of the arrays and [one of the masks](#t3toolbox.uniform.masks.UT3Masks.direct_sum), and a difference is `x.direct_sum(-y)`:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()
ux, x_masks = ut3.from_t3(x)
uy, y_masks = ut3.from_t3(y)

uz, z_masks = (2 * ux).direct_sum(-uy / 4), x_masks.direct_sum(y_masks)
print(np.allclose(ut3.to_dense(uz, z_masks), 2 * X - Y / 4))
print(np.isclose(ut3.inner(ux, uy, x_masks, y_masks), np.sum(X * Y)), np.isclose(ut3.norm(ux, x_masks), np.linalg.norm(X)))
```

```text
True
True True
```

All the ranks add, the two boundary TT ranks included, and so do the padded sizes `n` and `r`. Close the boundary legs with
[`ut3.squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails) to bring them back to 1, before
truncating the sum or adding to it again:

```python
us, s_masks = ux.direct_sum(uy), x_masks.direct_sum(y_masks)
print(ux)
print(uy)
print(us)
print(s_masks.tucker_ranks, s_masks.tt_ranks)
us, s_masks = ut3.squash_tails(us, s_masks)
print(s_masks.tt_ranks, np.allclose(ut3.to_dense(us, s_masks), X + Y))
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3)
UT3Supercores(shape=(10, 11, 12), N=12, n=3, r=2)
UT3Supercores(shape=(10, 11, 12), N=12, n=8, r=5)
[5 8 4] [2 5 4 2]
[1 5 4 1] True
```

`+` and `-` themselves are refused, since the sum has other masks than its terms:

```python
try:
    ux + uy
except TypeError as e:
    print('TypeError:', e)
```

```text
TypeError: The sum of two uniform T3s is x.direct_sum(y), with x_masks.direct_sum(y_masks) for its masks, and the difference x.direct_sum(-y): its boundary legs are those of both, and ut3.squash_tails closes them (docs/boundary_legs.md). For a vector v of the space of cores, the point x + v is ut3.COREWISE.retract(x, v, masks), and the tensor of v ut3.pushforward(x, v, masks).
```

By default the legs are closed with ones. For two T3s that stand in a larger network, whose rest closes their legs with vectors `a` and `b`
([boundary legs](../boundary_legs.md#the-uniform-layer)), close the direct sum with those of both operands, joined end to end. A closing vector is
`r` long:

```python
a, b = np.random.randn(ux.r), np.random.randn(ux.r)  # what closes the legs of ux
c, d = np.random.randn(uy.r), np.random.randn(uy.r)  # and of uy; in one environment they are the same vectors
uv, v_masks = ut3.squash_tails(ux.direct_sum(uy), x_masks.direct_sum(y_masks), np.concatenate([a, c]), np.concatenate([b, d]))
print(v_masks.tt_ranks, np.allclose(ut3.to_dense(uv, v_masks), ut3.to_dense(ux, x_masks, a, b) + ut3.to_dense(uy, y_masks, c, d)))
```

```text
[1 5 4 1] True
```

The elementwise product is [`elementwise_product`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.elementwise_product) of the arrays, and its masks are the [`kronecker`](#t3toolbox.uniform.masks.UT3Masks.kronecker) of the masks. All ranks and padded sizes multiply, so
bring them down afterwards. [`ut3.t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd) truncates
by maximum rank only, with no tolerances, and keeps the padded sizes;
[`narrowed`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.narrowed) drops the padding:

```python
up, p_masks = ux.elementwise_product(uy), x_masks.kronecker(y_masks)
print(np.allclose(ut3.to_dense(up, p_masks), X * Y))
print(up, p_masks.tucker_ranks, p_masks.tt_ranks)

up, p_masks, _, _ = ut3.t3svd(up, p_masks, max_tucker_ranks=4, max_tt_ranks=3)
up, p_masks = up.narrowed(n=4, r=3), p_masks.narrowed(n=4, r=3)
print(up, p_masks.tucker_ranks, p_masks.tt_ranks)
```

```text
True
UT3Supercores(shape=(10, 11, 12), N=12, n=15, r=6) [ 6 15  4] [1 6 4 1]
UT3Supercores(shape=(10, 11, 12), N=12, n=4, r=3) [4 4 3] [1 3 3 1]
```

[How do I convert between ragged and uniform representations?](ragged_uniform.md) covers
`from_t3`, `to_t3` and the padded sizes. [Uniform masks vs ranks](../uniform_masks_vs_ranks.md)
explains how the ranks of a uniform T3 behave under `direct_sum` and `elementwise_product`.

## Tangent vectors

Complete program: [arithmetic_tangent.py](../../examples/howdoi/arithmetic_tangent.py)

A [`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent) is a tangent vector to the manifold of fixed-rank
T3s at a point `x`. Tangent vectors at the same point form a vector space, so
[`+`](#t3toolbox.tangent_vectors.T3Tangent.__add__), [`-`](#t3toolbox.tangent_vectors.T3Tangent.__sub__) and
scaling never change the ranks:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p = t3t.MANIFOLD.base_point(x)  # x at its frame
frame = p.frame                 # the tangent space at x
u = t3t.MANIFOLD.randn(frame)  # two tangent vectors at x
v = t3t.MANIFOLD.randn(frame)
X, U, V = x.to_dense(), u.to_dense(), v.to_dense()

w = u + 2 * v - 0.25 * u
print(np.allclose(w.to_dense(), U + 2 * V - 0.25 * U))
```

```text
True
```

Both vectors must be tangent at the same point:

```python
x2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
u2 = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x2).frame)
try:
    u + u2
except ValueError as e:
    print('ValueError:', e)
```

```text
ValueError: +: the two are at different frames. Coordinates combine at the same frame; run inside safety.unsafe() to skip this numerical check.
```

### Inner products and norms

The inner product and norm live on the geometry, not on the vector:
[`MANIFOLD.inner`](#t3toolbox.manifold.ManifoldGeometry.inner) and
[`MANIFOLD.norm`](#t3toolbox.manifold.ManifoldGeometry.norm).

```python
print(np.isclose(t3t.MANIFOLD.inner(u, v), np.sum(U * V)))
print(np.isclose(t3t.MANIFOLD.norm(u), np.linalg.norm(U)))
```

```text
True
True
```

They gauge both vectors first, so they are right on any coordinates. The bare dot of the stored
coordinates, [`coordinate_dot`](#t3toolbox.tangent_vectors.T3Tangent.coordinate_dot), is the
inner product only for **gauged** coordinates. Vectors from `MANIFOLD.randn` and `MANIFOLD.riesz` are
gauged, and so are their sums and multiples. A vector built another way may not be:

```python
g = t3t.MANIFOLD.randn(frame, entrywise=True)  # a tangent vector at x that is not gauged
G = g.to_dense()
print(g.is_gauged())
print(np.isclose(t3t.MANIFOLD.inner(u, g), np.sum(U * G)))  # gauges first: right
print(np.isclose(u.coordinate_dot(g), np.sum(U * G)))      # the bare dot: wrong
```

```text
False
True
False
```

[`gauged`](#t3toolbox.tangent_vectors.T3Tangent.gauged) returns the same tangent vector in
gauged coordinates, on which the bare dot is right:

```python
g_gauged = g.gauged()
print(g_gauged.is_gauged(), np.allclose(g_gauged.to_dense(), G))
print(np.isclose(u.coordinate_dot(g_gauged), np.sum(U * G)))
```

```text
True True
True
```

[Numerical contracts](../numerical_contracts.md) lists what each operation checks.
[How do I turn the numerical safety checks on and off?](safety.md) shows when the checks run.

### Add a tangent vector to a T3

Convert it with [`to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3). A tangent vector is a T3 of
doubled ranks, the first and the last TT rank included; adding the point as a vector,
[`p.as_tangent()`](#t3toolbox.tangent_vectors.T3BasePoint.as_tangent), gives `x + u` at those
same doubled ranks. Close the two ends with the vectors of
[`to_t3_boundaries`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_boundaries), which leaves TT ranks of 1 there
([why](closing_tangents.md#split-a-tangent-vector-into-two-pieces)):

```python
print(u.to_t3().tucker_ranks, u.to_t3().tt_ranks)

s = (p.as_tangent() + u).to_t3().squash_tails(*u.to_t3_boundaries())
print(s.tucker_ranks, s.tt_ranks)
print(np.allclose(s.to_dense(), X + U))
```

```text
(6, 10, 4) (2, 6, 4, 2)
(6, 10, 4) (1, 6, 4, 1)
True
```

To step along `u` and stay at the ranks of `x`, use
[`MANIFOLD.retract`](#t3toolbox.manifold.ManifoldGeometry.retract) instead. The result agrees with
`x + u` to first order in `u`:

```python
step = 0.01 * u
x_new = t3t.MANIFOLD.retract(p, step)
print(x_new.tucker_ranks, x_new.tt_ranks)
error = np.linalg.norm(x_new.to_dense() - (X + 0.01 * U))
print(error < 0.01 * t3t.MANIFOLD.norm(step))  # far smaller than the step itself
```

```text
(3, 5, 2) (1, 3, 2, 1)
True
```

[Frames and coordinates](../frame_variations.md) describes how a tangent vector is stored.
[How do I work with tangent vectors?](tangent_vectors.md#retract-and-transport) covers retraction
and transport.

### Uniform tangent vectors

Complete program: [arithmetic_uniform_tangent.py](../../examples/howdoi/arithmetic_uniform_tangent.py)

[`ut3.MANIFOLD.base_point`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point) gives the point and the masks of its frame, and these go with every vector there.
Scalar multiples need no masks. A sum does, since safe mode compares the two frames at the real slots. The T3 of a tangent vector,
[`ut3.tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3), has
[closing vectors of its own](closing_tangents.md#uniform-tangent-vectors):

```python
import numpy as np
import t3toolbox.uniform as ut3

np.random.seed(0)
ux, x_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p, masks = ut3.MANIFOLD.base_point(ux, x_masks)
u, v = ut3.MANIFOLD.randn(p.frame, masks), ut3.MANIFOLD.randn(p.frame, masks)
X = ut3.to_dense(ux, x_masks)
U, V = ut3.tangent_to_dense(u, masks), ut3.tangent_to_dense(v, masks)

w = ut3.tangent_add(0.75 * u, 2 * v, masks)
print(np.allclose(ut3.tangent_to_dense(w, masks), 0.75 * U + 2 * V))
print(np.isclose(ut3.MANIFOLD.inner(u, v, masks), np.sum(U * V)))
print(np.isclose(ut3.MANIFOLD.norm(u, masks), np.linalg.norm(U)))

g = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)  # not gauged
G = ut3.tangent_to_dense(g, masks)
print(ut3.is_gauged(g, masks), ut3.is_gauged(ut3.gauged(g, masks), masks))
print(np.isclose(ut3.MANIFOLD.inner(u, g, masks), np.sum(U * G)))
g2 = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)
print(np.isclose(ut3.tangent_coordinate_dot(g, g2, masks), np.sum(G * ut3.tangent_to_dense(g2, masks))))  # the bare dot: wrong

s = ut3.tangent_add(p.as_tangent(), u, masks)  # x + u, as a vector
print(np.allclose(ut3.tangent_to_dense(s, masks), X + U))
z, z_masks = ut3.tangent_to_ut3(s, masks)  # and as a uniform T3
print(np.allclose(ut3.to_dense(z, z_masks, *ut3.tangent_to_ut3_boundaries(s)), X + U))
```

```text
True
True
True
False True
True
False
True
True
```

## Backend: Tucker tensor trains

Every operator above delegates to a plain function that takes and returns raw arrays. Call the
functions directly if you work without the classes.

### Ragged cores

Complete program: [arithmetic_backend_t3.py](../../examples/howdoi/arithmetic_backend_t3.py)

The raw data of a T3 is the pair `(tucker_cores, tt_cores)`, and the functions are in
[`t3toolbox.backend.algebra.t3_linalg`](#t3toolbox.backend.algebra.t3_linalg):

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_linalg, t3_svd
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
X, Y = t3_to_dense(x), t3_to_dense(y)

print(np.allclose(t3_to_dense(t3_linalg.t3_add(x, y)), X + Y))
print(np.allclose(t3_to_dense(t3_linalg.t3_add(x, t3_linalg.t3_scale(y, -1.0))), X - Y))
print(np.allclose(t3_to_dense(t3_linalg.t3_plus_scalar(x, 1.5)), X + 1.5))
print(np.allclose(t3_to_dense(t3_linalg.t3_mult(x, y)), X * Y))
print(np.isclose(t3_linalg.t3_inner_product(x, y), np.sum(X * Y)))
print(np.isclose(t3_linalg.t3_norm(x), np.linalg.norm(X)))
```

```text
True
True
True
True
True
True
```

Truncated products and rounding return raw cores too:

```python
q = t3_linalg.t3m_inplace_fused(x, y, max_tucker_ranks=4, max_tt_ranks=3)
print([core.shape for core in q[1]])  # the TT cores of the product

z, tucker_singular_values, tt_singular_values = t3_svd.t3svd(t3_linalg.t3_add(x, y))
print(np.allclose(t3_to_dense(z), X + Y))
```

```text
[(1, 4, 3), (3, 4, 3), (3, 3, 1)]
True
```

### Corewise arithmetic is not tensor arithmetic

[`t3toolbox.backend.base.corewise`](#t3toolbox.backend.base.corewise) adds, scales and takes dot products of the **cores**,
entry by entry. That is arithmetic on coordinates: gradients with respect to the cores, optimizer
state, the coordinates of a tangent vector. Applied to the cores of two T3s, it does not add the
tensors:

```python
import t3toolbox.backend.base.corewise as cw

c = cw.corewise_add(x, y)
print(np.allclose(t3_to_dense(c), X + Y))
```

```text
False
```

### Uniform supercores

Complete program: [arithmetic_backend_uniform.py](../../examples/howdoi/arithmetic_backend_uniform.py)

A uniform T3 in the backend is three values: `cores`, the two supercores `(tucker_supercore, tt_supercore)`; its `shape`; and its `masks`,
`(tucker_edge_mask, tt_edge_mask)`. The functions are in
[`t3toolbox.backend.algebra.ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg). They take the supercores, and the `shape` where the mode sizes matter. They take no masks: every slot of the ranks is real. So mask once, with
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks), and compute with the result. Where a function that needs the masks follows,
here the T3-SVD, do to them what was done to the supercores:
[`ut3_direct_sum_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_direct_sum_masks),
[`ut3_squash_tails_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_squash_tails_masks).

```python
import numpy as np
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra import ut3_linalg, ut3_masking, ut3_operations, ut3_svd
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x, masks_x = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y, masks_y = ut3.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
shape, masks_x, masks_y = x.shape, masks_x.data, masks_y.data
x, y = ut3_apply_masks(x.supercores, shape, masks_x), ut3_apply_masks(y.supercores, shape, masks_y)  # zero outside the real slots
X, Y = ut3_to_dense(x, shape), ut3_to_dense(y, shape)

s = ut3_linalg.ut3_direct_sum(x, y)
minus_y = ut3_linalg.ut3_scale(y, -1.0)
print(np.allclose(ut3_to_dense(s, shape), X + Y))
print(np.allclose(ut3_to_dense(ut3_linalg.ut3_direct_sum(x, minus_y), shape), X - Y))
print(np.isclose(ut3_linalg.ut3_inner(x, y, shape), np.sum(X * Y)))
print(np.isclose(ut3_linalg.ut3_norm(x, shape), np.linalg.norm(X)))

s = ut3_operations.ut3_squash_tails(s)  # the sum, its boundary TT ranks 1 again
masks = ut3_masking.ut3_squash_tails_masks(ut3_masking.ut3_direct_sum_masks(masks_x, masks_y))
z, z_masks, tucker_singular_values, tt_singular_values = ut3_svd.ut3svd(s, shape, masks, max_tucker_ranks=4, max_tt_ranks=3)
print(z[0].shape, z[1].shape)  # the two supercores, at the widths of the sum
print(z_masks[0].sum(axis=-1), z_masks[1].sum(axis=-1))  # the ranks
```

```text
True
True
True
True
(3, 8, 12) (3, 5, 8, 5)
[4 4 3] [1 3 3 1]
```

To go between the two kinds of raw data, use
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) and
[`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3).

## Backend: tangent vectors

The raw data of a tangent vector is two tuples. The **frame** fixes the point, and the
**coordinates** are the coordinates of the vector. The tangent vector is linear in its coordinates,
so here arithmetic on coordinates is the right tool: adding coordinates adds tangent vectors, and
for gauged coordinates the coordinate dot product is the inner product. The backend never checks
the gauge.

### Ragged coordinates

Complete program: [arithmetic_backend_tangent.py](../../examples/howdoi/arithmetic_backend_tangent.py)

The frame is `(down, up, left, right)` cores and the coordinates are
`(tucker_coordinates, tt_coordinates)`. The arithmetic is [`t3toolbox.backend.base.corewise`](#t3toolbox.backend.base.corewise),
and the conversions are in [`t3toolbox.backend.algebra.tv_operations`](#t3toolbox.backend.algebra.tv_operations):

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p = t3t.t3_orthogonal_representations(x)
point, centers = p.frame, p.centers  # the frame, and the point's centers
frame = point.data                         # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (V, H), gauged
v = t3t.MANIFOLD.randn(point).coordinates
g = t3t.MANIFOLD.randn(point, entrywise=True).coordinates  # not gauged
X = x.to_dense()
U, V, G = (tv_operations.tv_to_dense(frame, t) for t in (u, v, g))

w = cw.corewise_add(u, cw.corewise_scale(v, 2.0))
print(np.allclose(tv_operations.tv_to_dense(frame, w), U + 2 * V))
print(np.isclose(cw.corewise_dot(u, v), np.sum(U * V)))
print(np.isclose(cw.corewise_norm(u), np.linalg.norm(U)))
```

```text
True
True
True
```

Gauge with
[`tv_oblique_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_oblique_gauge_projection)
before taking an inner product:

```python
print(np.isclose(cw.corewise_dot(u, g), np.sum(U * G)))  # not gauged: wrong
g_gauged = tv_operations.tv_oblique_gauge_projection(frame, g)
print(np.isclose(cw.corewise_dot(u, g_gauged), np.sum(U * G)))
```

```text
False
True
```

[`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) converts a tangent vector to the cores of
a T3, and [`tv_to_t3_boundaries`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3_boundaries) gives
the vectors that close it. For `x + u`, add the last TT center `Hc[d-1]` to the last TT slot of `u` first:

```python
Vc, Hc = centers
s = tv_operations.tv_to_t3(frame, (u[0], u[1][:-1] + (u[1][-1] + Hc[-1],)))
print(np.allclose(t3_to_dense(s, *tv_operations.tv_to_t3_boundaries(frame, u)), X + U))
```

```text
True
```

`corewise_dot` and `corewise_norm` sum over every axis. For stacked tangent vectors, keep the
stack axes with [`corewise_stack_dot`](#t3toolbox.backend.base.corewise.corewise_stack_dot) and
[`corewise_stack_norm`](#t3toolbox.backend.base.corewise.corewise_stack_norm).

### Uniform coordinates

Complete program: [arithmetic_backend_uniform_tangent.py](../../examples/howdoi/arithmetic_backend_uniform_tangent.py)

A uniform frame in the backend is three values: `frame`, the four supercores `(down, up, left, right)`; its `shape`; and its four masks. The
coordinates are two supercores `(tucker_coordinates, tt_coordinates)`, read through the frame's masks. Add and scale them as
arrays. The other operations are in
[`t3toolbox.backend.algebra.utv_operations`](#t3toolbox.backend.algebra.utv_operations); those that take no
frame take the masks the coordinates are read through,
[`ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks) of the frame's:

```python
import numpy as np
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra import ufv_masking, utv_operations

np.random.seed(0)
x, x_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p, p_masks = ut3.orthogonal_representations(x, x_masks)  # the point at its frame, and the masks of the frame
frame, shape, frame_masks = p.frame.supercores, p.shape, p_masks.data  # frame: (down, up, left, right)
masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through

u = ut3.MANIFOLD.randn(p.frame, p_masks).coordinates  # (tucker_coordinates, tt_coordinates)
v = ut3.MANIFOLD.randn(p.frame, p_masks).coordinates
g = ut3.MANIFOLD.randn(p.frame, p_masks, entrywise=True).coordinates  # not gauged
X = ut3.to_dense(x, x_masks)

def dense(t):  # the tensor of coordinates t at frame
    return utv_operations.utv_to_dense(*utv_operations.utv_apply_masks(frame, t, shape, frame_masks), shape)

U, V, G = (dense(t) for t in (u, v, g))

w = (u[0] + 2.0 * v[0], u[1] + 2.0 * v[1])
print(np.allclose(dense(w), U + 2 * V))
print(np.isclose(utv_operations.utv_corewise_inner(u, v, shape, masks, 0), np.sum(U * V)))  # 0: no stack axes
print(np.isclose(utv_operations.utv_corewise_inner(u, u, shape, masks, 0) ** 0.5, np.linalg.norm(U)))

print(np.isclose(utv_operations.utv_corewise_inner(u, g, shape, masks, 0), np.sum(U * G)))  # not gauged: wrong
g_gauged = utv_operations.utv_oblique_gauge_projection(frame, g, shape, frame_masks)
print(np.isclose(utv_operations.utv_corewise_inner(u, g_gauged, shape, masks, 0), np.sum(U * G)))

Vc, Hc = p.centers  # x + u: add Hc[d-1] to the last TT slice, a slice (adding supercores is wrong on a stack)
s = (u[0], np.concatenate([u[1][:-1], (u[1][-1] + Hc[-1])[None]]))
print(np.allclose(dense(s), X + U))
```

```text
True
True
True
False
True
True
```

## See also

- [How do I round a Tucker tensor train with t3svd?](rounding.md)
- [How do I work with tangent vectors?](tangent_vectors.md): frames, the gauge, retraction and transport.
- [How do I check a result against the dense tensor, and compare two objects?](checking.md): `allclose`, distances, and why `==` raises.
- [How do I work with stacked objects?](stacking.md)
- [How do I convert between ragged and uniform representations?](ragged_uniform.md)
- [How do I weight a Tucker tensor train or a tangent vector?](weights.md): weighted norms and inner products.
- [How do I turn the numerical safety checks on and off?](safety.md): the gauge check, and when it is skipped.
- [T3-SVD and minimal ranks](../t3svd_minimal_ranks.md): why rounding leaves the ranks it does.
- [Choosing a `t3m` method](../t3m_methods.md): truncated elementwise products.
- [Edge weighting](../weighting.md): weighted norms and inner products.
- [Batching and stacking](../batching_and_stacking.md): stack axes.
- [Frames and coordinates](../frame_variations.md): how tangent vectors are stored, and the gauge.
- [Numerical contracts](../numerical_contracts.md): what each operation checks in safe mode.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data),
[`tucker_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`stack_shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack_shape),
[`+`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__add__),
[`-`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__sub__),
[unary `-`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__neg__),
[`*`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__mul__),
[`/`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__truediv__),
[`t3m`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3m),
[`inner`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.inner),
[`norm`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm),
[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`sum_stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum_stack)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`randn`](#t3toolbox.uniform.tucker_tensor_train.randn),
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense),
[`squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails),
[`inner`](#t3toolbox.uniform.tucker_tensor_train.inner),
[`norm`](#t3toolbox.uniform.tucker_tensor_train.norm),
[`t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`direct_sum`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.direct_sum),
[`elementwise_product`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.elementwise_product),
[`narrowed`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.narrowed).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`direct_sum`](#t3toolbox.uniform.masks.UT3Masks.direct_sum),
[`kronecker`](#t3toolbox.uniform.masks.UT3Masks.kronecker),
[`narrowed`](#t3toolbox.uniform.masks.UT3Masks.narrowed),
[`tucker_ranks`](#t3toolbox.uniform.masks.UT3Masks.tucker_ranks),
[`tt_ranks`](#t3toolbox.uniform.masks.UT3Masks.tt_ranks)

[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent):
[`+`](#t3toolbox.tangent_vectors.T3Tangent.__add__),
[`-`](#t3toolbox.tangent_vectors.T3Tangent.__sub__),
[unary `-`](#t3toolbox.tangent_vectors.T3Tangent.__neg__),
[`*`](#t3toolbox.tangent_vectors.T3Tangent.__mul__),
[`to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3),
[`to_dense`](#t3toolbox.tangent_vectors.T3Tangent.to_dense),
[`is_gauged`](#t3toolbox.tangent_vectors.T3Tangent.is_gauged),
[`coordinates`](#t3toolbox.tangent_vectors.T3Tangent.coordinates)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`tangent_add`](#t3toolbox.uniform.tangent_vectors.tangent_add),
[`gauged`](#t3toolbox.uniform.tangent_vectors.gauged),
[`is_gauged`](#t3toolbox.uniform.tangent_vectors.is_gauged),
[`tangent_coordinate_dot`](#t3toolbox.uniform.tangent_vectors.tangent_coordinate_dot),
[`tangent_to_dense`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense),
[`tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3),
[`tangent_to_ut3_boundaries`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3_boundaries),
[`orthogonal_representations`](#t3toolbox.uniform.tangent_vectors.orthogonal_representations),
[`UT3BasePointSupercores.as_tangent`](#t3toolbox.uniform.tangent_vectors.UT3BasePointSupercores.as_tangent).
[`ut3.MANIFOLD`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry):
[`base_point`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point),
[`randn`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.randn),
[`inner`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.inner),
[`norm`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.norm)

Geometries. [`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`inner`](#t3toolbox.manifold.ManifoldGeometry.inner),
[`norm`](#t3toolbox.manifold.ManifoldGeometry.norm),
[`gauged`](#t3toolbox.tangent_vectors.T3Tangent.gauged),
[`retract`](#t3toolbox.manifold.ManifoldGeometry.retract).
Safety: [`unsafe`](#t3toolbox.safety.unsafe)

Backend, ragged T3s. [`t3_linalg`](#t3toolbox.backend.algebra.t3_linalg):
[`t3_add`](#t3toolbox.backend.algebra.t3_linalg.t3_add),
[`t3_scale`](#t3toolbox.backend.algebra.t3_linalg.t3_scale),
[`t3_plus_scalar`](#t3toolbox.backend.algebra.t3_linalg.t3_plus_scalar),
[`t3_mult`](#t3toolbox.backend.algebra.t3_linalg.t3_mult),
[`t3m_inplace_fused`](#t3toolbox.backend.algebra.t3_linalg.t3m_inplace_fused),
[`t3_inner_product`](#t3toolbox.backend.algebra.t3_linalg.t3_inner_product),
[`t3_norm`](#t3toolbox.backend.algebra.t3_linalg.t3_norm).
[`t3_svd`](#t3toolbox.backend.algebra.t3_svd): [`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd).
[`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions):
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense)

Backend, uniform T3s. [`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg):
[`ut3_direct_sum`](#t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum),
[`ut3_scale`](#t3toolbox.backend.algebra.ut3_linalg.ut3_scale),
[`ut3_inner`](#t3toolbox.backend.algebra.ut3_linalg.ut3_inner),
[`ut3_norm`](#t3toolbox.backend.algebra.ut3_linalg.ut3_norm).
[`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails).
[`ut3_svd`](#t3toolbox.backend.algebra.ut3_svd): [`ut3svd`](#t3toolbox.backend.algebra.ut3_svd.ut3svd).
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`ut3_direct_sum_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_direct_sum_masks)

Backend, ragged tangent vectors. [`corewise`](#t3toolbox.backend.base.corewise):
[`corewise_add`](#t3toolbox.backend.base.corewise.corewise_add),
[`corewise_sub`](#t3toolbox.backend.base.corewise.corewise_sub),
[`corewise_scale`](#t3toolbox.backend.base.corewise.corewise_scale),
[`corewise_dot`](#t3toolbox.backend.base.corewise.corewise_dot),
[`corewise_norm`](#t3toolbox.backend.base.corewise.corewise_norm),
[`corewise_stack_dot`](#t3toolbox.backend.base.corewise.corewise_stack_dot),
[`corewise_stack_norm`](#t3toolbox.backend.base.corewise.corewise_stack_norm).
[`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense),
[`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3),
[`tv_oblique_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_oblique_gauge_projection)

Backend, uniform tangent vectors. [`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_corewise_inner`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner),
[`utv_oblique_gauge_projection`](#t3toolbox.backend.algebra.utv_operations.utv_oblique_gauge_projection),
[`utv_to_dense`](#t3toolbox.backend.algebra.utv_operations.utv_to_dense),
[`utv_apply_masks`](#t3toolbox.backend.algebra.utv_operations.utv_apply_masks),
[`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3),
[`ufv_masking.ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks)
