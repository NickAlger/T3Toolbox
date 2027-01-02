# How do I sum, average or marginalize over modes, or integrate against weights?

[← All "How do I ...?" pages](index.md)

Call [`x.sum(axis=...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum). Summing over some
modes returns a Tucker tensor train (T3) over the modes that remain; summing over all of them
returns a number. Nothing dense is formed. To integrate against quadrature weights, or to take an
expectation, multiply each Tucker core by the weights of its mode and then sum. A uniform T3 has
the full sum only.

The table gives each operation in each layer, and each column is run as a complete program in the
section its heading links to. Ragged: `x` is a `TuckerTensorTrain`. Uniform: `x` is the padded arrays and
`masks` says which slots are real, and `ut3` is `t3toolbox.uniform`. Backend: `x` is the raw data (`.data`); on the
uniform backend it is the supercores alone, with `shape` and the masks beside it.
`ws` is a list of `d` weight vectors, one per mode, and `W` is the same weights as a rank-1 T3.

| To compute | [Ragged](#tucker-tensor-trains) | [Uniform](#uniform-tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|---|
| Sum over some modes | [`x.sum(axis=(1, 2))`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum) | none: [`ut3.to_t3(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.to_t3), then `sum(axis=(1, 2))` | [`t3_sum(x, axis=(1, 2))`](#t3toolbox.backend.algebra.t3_operations.t3_sum) | [`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3), then `t3_sum` |
| Sum over all modes | [`x.sum()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum) | [`ut3.sum(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.sum) | `t3_sum(x)` | [`ut3_full_sum(ut3_apply_masks(x, shape, masks))`](#t3toolbox.backend.sampling.ut3_sampling.ut3_full_sum) |
| Mean | `x.sum() / math.prod(x.shape)`; `x.sum(axis=1) / x.shape[1]` | `ut3.sum(x, masks) / math.prod(x.shape)` | the sum divided by the mode sizes | the sum divided by the mode sizes |
| Weight each mode | scale the Tucker cores, or [`x * W`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__mul__) | via `ut3.to_t3` | `(tuple(B * w for B, w in zip(x[0], ws)), x[1])` | multiply the Tucker supercore by the weights, zero-padded to `(d, N)` |
| Integral against weights | [`x.inner(W)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.inner), or weight then `sum()` | [`ut3.inner(x, W, masks, W_masks)`](#t3toolbox.uniform.tucker_tensor_train.inner) | weight, then `t3_sum`; or [`t3_inner_product(x, W)`](#t3toolbox.backend.algebra.t3_linalg.t3_inner_product) | weight, then `ut3_full_sum`; or [`ut3_inner(ut3_apply_masks(x, shape, masks), ut3_apply_masks(W, shape, W_masks), shape)`](#t3toolbox.backend.algebra.ut3_linalg.ut3_inner) |
| Any of these for a tangent vector `u` | [`u.to_t3()`](#t3toolbox.tangent_vectors.T3Tangent.to_t3) first, with its [legs closed](#tangent-vectors) | [`ut3.tangent_to_ut3(u, frame_masks)`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3) first, with its [legs closed](#tangent-vectors) | [`tv_to_t3(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) first | [`utv_to_ut3(frame, u)`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3) first, with its legs closed |

In the backend, `W`
is the raw data of a rank-1 T3, from
[`t3_from_canonical`](#t3toolbox.backend.algebra.t3_conversions.t3_from_canonical) (uniform: then
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3)); weighting then summing needs no `W`.

Two neighbours are different operations. [`sum_stack`](stacking.md#sum-over-the-stack) adds the
elements of a stack to each other, not the entries of a tensor. Contracting every mode with a
vector of your own is `apply`, one of the sampling operations
([Entries, apply and probe](../entries_apply_probe.md)).

## Tucker tensor trains

Complete program: [marginals_t3.py](../../examples/howdoi/marginals_t3.py)

```python
import math
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results
```

### Sum over modes

[`sum`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum) takes a mode, a tuple of modes, or
nothing (every mode). Negative modes count from the end:

```python
m = x.sum(axis=1)
print(m.shape, np.allclose(m.to_dense(), X.sum(axis=1)))

m = x.sum(axis=(0, 2))
print(m.shape, np.allclose(m.to_dense(), X.sum(axis=(0, 2))))

print(x.sum(axis=-1).shape)  # the last mode

s = x.sum()
print(type(s).__name__, np.isclose(s, X.sum()))
```

```text
(10, 12) True
(11,) True
(10, 11)
float64 True
```

The result inherits its ranks from the cores that remain, and some may no longer be minimal.
[`t3svd()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) with no arguments removes the
excess without changing the tensor:

```python
m = x.sum(axis=1)
m_small, _, _ = m.t3svd()
print(m.tucker_ranks, m.tt_ranks, '->', m_small.tucker_ranks, m_small.tt_ranks)
print(np.allclose(m_small.to_dense(), X.sum(axis=1)))
```

```text
(3, 2) (1, 2, 1) -> (2, 2) (1, 2, 1)
True
```

[How do I round a Tucker tensor train with t3svd?](rounding.md) covers `t3svd` in full.

### Averages

A mean is the sum divided by the number of entries summed, the product of the summed mode sizes.
`math.prod(x.shape)` is the number of entries of one tensor, also where `x` is a stack:

```python
print(np.allclose((x.sum(axis=1) / x.shape[1]).to_dense(), X.mean(axis=1)))
print(np.allclose((x.sum(axis=(0, 2)) / math.prod([x.shape[0], x.shape[2]])).to_dense(),
                  X.mean(axis=(0, 2))))
print(np.isclose(x.sum() / math.prod(x.shape), X.mean()))
```

```text
True
True
True
```

### Weighted sums and integrals

A quadrature rule, or a probability weight per index, gives one weight vector per mode. The
weighted tensor multiplies each entry `X[i, j, k]` by `w0[i] * w1[j] * w2[k]`. Multiply each Tucker
core by its mode's weights to get it: the ranks do not change, and a mode with no weights keeps its
core.

```python
ws = [np.random.rand(N) for N in x.shape]  # one weight per index of each mode
xw = t3t.TuckerTensorTrain(tuple(B * w for B, w in zip(x.tucker_cores, ws)), x.tt_cores)
print(xw.tucker_ranks, xw.tt_ranks)
print(np.isclose(xw.sum(), np.einsum('ijk,i,j,k->', X, *ws)))  # the integral
print(np.allclose(xw.to_dense(), np.einsum('ijk,i,j,k->ijk', X, *ws)))  # the weighted tensor
```

```text
(3, 5, 2) (1, 3, 2, 1)
True
True
```

To integrate over some modes only, weight just those:

```python
B0, B1, B2 = x.tucker_cores
partial = t3t.TuckerTensorTrain((B0, B1 * ws[1], B2 * ws[2]), x.tt_cores).sum(axis=(1, 2))
print(partial.shape, np.allclose(partial.to_dense(), np.einsum('ijk,j,k->i', X, ws[1], ws[2])))
```

```text
(10,) True
```

The same weights as a T3 have rank 1, built with
[`from_canonical`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_canonical). The integral
is then an inner product, and the elementwise product
[`x * W`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__mul__) is the weighted tensor, at the
ranks of `x`:

```python
W = t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws])  # factors of shape (1, Ni)
print(np.isclose(x.inner(W), np.einsum('ijk,i,j,k->', X, *ws)))
print((x * W).tucker_ranks, (x * W).tt_ranks, np.allclose((x * W).to_dense(), xw.to_dense()))
```

```text
True
(3, 5, 2) (1, 3, 2, 1) True
```

### Marginals of a probability table

A nonnegative T3 that sums to one is a joint distribution over its modes. Here a mixture of four
product distributions, built with `from_canonical` and normalized with `sum`. Its marginals are
partial sums, and an expectation is a weighted sum:

```python
factors = [np.random.rand(4, N) for N in (10, 11, 12)]  # four nonnegative rank-1 terms
p = t3t.TuckerTensorTrain.from_canonical(factors)
p = p / p.sum()
P = p.to_dense()

p01 = p.sum(axis=2)       # the joint marginal of modes 0 and 1, a 10 x 11 table
p0 = p.sum(axis=(1, 2))   # the marginal of mode 0
print(p01.shape, np.allclose(p01.to_dense(), P.sum(axis=2)))
print(p0.shape, np.isclose(p0.to_dense().sum(), 1.0))

i0 = np.arange(10)        # the expected value of the index of mode 0
p_i0 = t3t.TuckerTensorTrain((p.tucker_cores[0] * i0,) + p.tucker_cores[1:], p.tt_cores)
print(np.isclose(p_i0.sum(), np.sum(P.sum(axis=(1, 2)) * i0)))
```

```text
(10, 11) True
(10,) True
True
```

A conditional distribution divides by a marginal, and there is no elementwise division of T3s
([What raises](arithmetic.md#what-raises)).

## Stacked Tucker tensor trains

Complete program: [marginals_stacked.py](../../examples/howdoi/marginals_stacked.py)

On a stacked T3, `axis` counts modes, not stack axes. Each element is summed separately, and the
full sum returns one number per element:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
XS = xs.to_dense()  # dense, shape (4, 10, 11, 12)

m = xs.sum(axis=(0, 2))
print(m.stack_shape, m.shape, np.allclose(m.to_dense(), XS.sum(axis=(1, 3))))
print(xs.sum().shape, np.allclose(xs.sum(), XS.sum(axis=(1, 2, 3))))
```

```text
(4,) (11,) True
(4,) True
```

Scaling the Tucker cores broadcasts the weights over the stack; for different weights per element,
give `w` the shape `stack_shape + (N,)` and write `B * w[..., None, :]`. A rank-1 weight T3 does not
broadcast: `*` and `inner` need equal stack shapes.

```python
ws = [np.random.rand(N) for N in xs.shape]
xw = t3t.TuckerTensorTrain(tuple(B * w for B, w in zip(xs.tucker_cores, ws)), xs.tt_cores)
print(np.allclose(xw.sum(), np.einsum('sijk,i,j,k->s', XS, *ws)))

W = t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws])  # not stacked
try:
    xs.inner(W)
except ValueError:
    print('xs.inner(W) raises ValueError')
```

```text
True
xs.inner(W) raises ValueError
```

## Uniform Tucker tensor trains

Complete program: [marginals_uniform.py](../../examples/howdoi/marginals_uniform.py)

A uniform T3 is two objects, the padded arrays and the [masks](#t3toolbox.uniform.masks.UT3Masks) that say which of their slots are real. It has
the full [`sum`](#t3toolbox.uniform.tucker_tensor_train.sum) (and so the full mean), and [`inner`](#t3toolbox.uniform.tucker_tensor_train.inner) with a rank-1 weight T3 gives the integral:

```python
import math
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux, masks = ut3.from_t3(x)

print(np.isclose(ut3.sum(ux, masks), X.sum()))
print(np.isclose(ut3.sum(ux, masks) / math.prod(ux.shape), X.mean()))

ws = [np.random.rand(N) for N in x.shape]
uW, W_masks = ut3.from_t3(t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws]))
print(np.isclose(ut3.inner(ux, uW, masks, W_masks), np.einsum('ijk,i,j,k->', X, *ws)))
```

```text
True
True
True
```

There is no sum over some of the modes. Convert to a ragged T3 with
[`ut3.to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3) and sum that:

```python
m = ut3.to_t3(ux, masks).sum(axis=1)
print(np.allclose(m.to_dense(), X.sum(axis=1)))
```

```text
True
```

## Tangent vectors

Complete program: [marginals_tangent.py](../../examples/howdoi/marginals_tangent.py)

A tangent vector has no `sum`. Convert it to a T3 with
[`to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3) (twice the ranks of the point), close its two ends, which
are [two blocks wide](closing_tangents.md), with the vectors of
[`to_t3_boundaries`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_boundaries), then sum. On the uniform layer
[`ut3.tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3) and
[`ut3.tangent_to_ut3_boundaries`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3_boundaries) do the same, for the full sum:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame)  # a tangent vector at x
U = u.to_dense()

z = u.to_t3().squash_tails(*u.to_t3_boundaries())
print(np.allclose(z.sum(axis=0).to_dense(), U.sum(axis=0)))
print(np.isclose(z.sum(), U.sum()))

p, masks = ut3.MANIFOLD.base_point(*ut3.from_t3(x))
uu = ut3.MANIFOLD.randn(p.frame, masks)
UU = ut3.tangent_to_dense(uu, masks)
t, t_masks = ut3.squash_tails(*ut3.tangent_to_ut3(uu, masks), *ut3.tangent_to_ut3_boundaries(uu))  # a uniform T3 with the tensor of uu
print(np.isclose(ut3.sum(t, t_masks), UU.sum()))
```

```text
True
True
True
```

The integral against a rank-1 weight T3 is an `inner`:

```python
ws = [np.random.rand(N) for N in x.shape]
uW, W_masks = ut3.from_t3(t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws]))
integral = np.einsum('ijk,i,j,k->', UU, *ws)
print(np.isclose(ut3.inner(t, uW, t_masks, W_masks), integral))
```

```text
True
```

The sum is linear, so the sum of `u` is the derivative of the sum of `x` in the direction `u`.

## Backend

The frontend `sum` delegates to plain functions on the raw arrays.

### Ragged cores

Complete program: [marginals_backend_t3.py](../../examples/howdoi/marginals_backend_t3.py)

[`t3_sum`](#t3toolbox.backend.algebra.t3_operations.t3_sum) takes the pair `(tucker_cores, tt_cores)` and
returns the same kind of pair, or a number when every mode is summed. Weighting is a multiply on
the Tucker cores:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_conversions, t3_linalg, t3_operations, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x_object = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
x = x_object.data  # (tucker_cores, tt_cores)
X = t3_to_dense(x)

m = t3_operations.t3_sum(x, axis=(0, 2))  # (tucker_cores, tt_cores) of mode 1
print(np.allclose(t3_to_dense(m), X.sum(axis=(0, 2))))
print(np.isclose(t3_operations.t3_sum(x), X.sum()))

ws = [np.random.rand(N) for N in X.shape]
xw = (tuple(B * w for B, w in zip(x[0], ws)), x[1])
print(np.isclose(t3_operations.t3_sum(xw), np.einsum('ijk,i,j,k->', X, *ws)))

W = t3_conversions.t3_from_canonical([w[None, :] for w in ws])  # rank-1 weights as raw cores
print(np.isclose(t3_linalg.t3_inner_product(x, W), np.einsum('ijk,i,j,k->', X, *ws)))
```

```text
True
True
True
True
```

For a tangent vector, [`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) gives the cores of
a T3 first, and [`tv_to_t3_boundaries`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3_boundaries) the vectors that close it:

```python
point = t3t.MANIFOLD.base_point(x_object).frame
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (tucker_coordinates, tt_coordinates)
U = tv_operations.tv_to_dense(frame, u)

z, (left, right) = tv_operations.tv_to_t3(frame, u), tv_operations.tv_to_t3_boundaries(frame, u)
print(np.isclose(t3_operations.t3_sum(z, left_boundary=left, right_boundary=right), U.sum()))
```

```text
True
```

### Uniform supercores

Complete program: [marginals_backend_uniform.py](../../examples/howdoi/marginals_backend_uniform.py)

[`ut3_full_sum`](#t3toolbox.backend.sampling.ut3_sampling.ut3_full_sum) takes
the two supercores `(tucker_supercore, tt_supercore)` and sums over every slot of them, so mask them first,
with [`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks). The Tucker supercore has shape `(d, n, N)`, with
every mode padded to the largest size `N` (and stack axes after `d`, if any), so pad the weights to
`(d, N)` with zeros and reshape them to broadcast. For a partial sum, convert with
[`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3) and use `t3_sum`.

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra import t3_operations, ut3_conversions, ut3_linalg, ut3_operations, utv_operations
from t3toolbox.backend.sampling import ut3_sampling
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x_object, x_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
shape, masks = x_object.shape, x_masks.data
x = ut3_apply_masks(x_object.supercores, shape, masks)  # (tucker_supercore, tt_supercore), zero in the padding
X = ut3_to_dense(x, shape)

print(np.isclose(ut3_sampling.ut3_full_sum(x), X.sum()))

ws = [np.random.rand(N) for N in X.shape]
d, N = x[0].shape[0], x[0].shape[-1]
padded = np.zeros((d, N))                      # pad with zeros
for i, w in enumerate(ws):
    padded[i, :len(w)] = w
B = x[0] * padded.reshape((d,) + (1,) * (x[0].ndim - 2) + (N,))  # broadcast over any stack and the rank axis n
print(np.isclose(ut3_sampling.ut3_full_sum((B, x[1])), np.einsum('ijk,i,j,k->', X, *ws)))

W, _, W_masks = ut3_conversions.t3_to_ut3(t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws]).data)
W = ut3_apply_masks(W, shape, W_masks)  # rank-1 weights
print(np.isclose(ut3_linalg.ut3_inner(x, W, shape), np.einsum('ijk,i,j,k->', X, *ws)))

m = t3_operations.t3_sum(ut3_conversions.ut3_to_t3(x, shape, masks), axis=1)
print(np.allclose(t3t.TuckerTensorTrain(*m).to_dense(), X.sum(axis=1)))
```

```text
True
True
True
True
```

For a tangent vector, [`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3) gives the
supercores of a uniform T3 first. Close its boundary legs with the vectors of
[`utv_to_ut3_boundaries`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3_boundaries):

```python
p, p_masks = ut3.MANIFOLD.base_point(x_object, x_masks)
frame, frame_masks = p.frame.supercores, p_masks.data    # frame: (down, up, left, right)
u = ut3.MANIFOLD.randn(p.frame, p_masks).coordinates     # (tucker_coordinates, tt_coordinates)
t = ut3_apply_masks(utv_operations.utv_to_ut3(frame, u), shape, utv_operations.utv_to_ut3_masks(frame_masks))
t = ut3_operations.ut3_squash_tails(t, *utv_operations.utv_to_ut3_boundaries(frame, u))  # its legs closed
U = ut3_to_dense(t, shape)

print(np.isclose(ut3_sampling.ut3_full_sum(t), U.sum()))

integral = np.einsum('ijk,i,j,k->', U, *ws)
print(np.isclose(ut3_linalg.ut3_inner(t, W, shape), integral))
```

```text
True
True
```

## See also

- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md): the elementwise product and
  the inner product.
- [How do I round a Tucker tensor train with t3svd?](rounding.md)
- [How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?](modes.md): keep some indices of a mode, or fix one.
- [How do I work with stacked objects?](stacking.md): `sum_stack`, which sums over the stack.
- [Entries, apply and probe](../entries_apply_probe.md): contracting modes with vectors.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`from_canonical`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_canonical),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.shape),
[`tucker_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`stack_shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack_shape),
[`sum`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum),
[`*`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__mul__),
[`/`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__truediv__),
[`inner`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.inner),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3),
[`sum`](#t3toolbox.uniform.tucker_tensor_train.sum),
[`inner`](#t3toolbox.uniform.tucker_tensor_train.inner),
[`squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails)

Tangent vectors: [`T3Tangent.to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3),
[`T3Tangent.to_dense`](#t3toolbox.tangent_vectors.T3Tangent.to_dense),
[`tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3),
[`tangent_to_ut3_boundaries`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3_boundaries),
[`tangent_to_dense`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense),
[`MANIFOLD.base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn)

Backend, ragged. [`t3_operations`](#t3toolbox.backend.algebra.t3_operations):
[`t3_sum`](#t3toolbox.backend.algebra.t3_operations.t3_sum).
[`t3_linalg`](#t3toolbox.backend.algebra.t3_linalg):
[`t3_inner_product`](#t3toolbox.backend.algebra.t3_linalg.t3_inner_product).
[`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions):
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense),
[`t3_from_canonical`](#t3toolbox.backend.algebra.t3_conversions.t3_from_canonical).
[`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3),
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense)

Backend, uniform. [`ut3_sampling`](#t3toolbox.backend.sampling.ut3_sampling):
[`ut3_full_sum`](#t3toolbox.backend.sampling.ut3_sampling.ut3_full_sum).
[`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg):
[`ut3_inner`](#t3toolbox.backend.algebra.ut3_linalg.ut3_inner).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks).
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3),
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3),
[`utv_to_ut3_boundaries`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3_boundaries).
[`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails)
