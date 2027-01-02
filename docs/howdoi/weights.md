# How do I weight a Tucker tensor train or a tangent vector?

[← All "How do I ...?" pages](index.md)

**Experimental**: edge weights live in `t3toolbox.experimental.weights` (`t3w` below) and `t3toolbox.experimental.weights_backend`, and
their interface may change in any release without notice.

An edge weight is a diagonal matrix placed on an internal edge of the network, stored as its
diagonal, one vector per edge. There are two kinds. A [`T3Weights`](#t3toolbox.experimental.weights.T3Weights)
weights the edges of a Tucker tensor train (T3): absorbing it into the cores gives a new T3, and the
weighted norm is the norm of that T3. A [`T3FrameWeights`](#t3toolbox.experimental.weights.T3FrameWeights)
is a diagonal metric on the coordinates (the coordinates) of a tangent vector. Both act on cores, so
the result depends on the representation, not only on the tensor.

This page builds weights by hand. Weights built from singular values are not covered here yet; see
[Edge weighting](../weighting.md). (Neither kind is the `weight=` of the fitting layer, which scales
residuals.)

- **Frontend**: `x`, `y` are T3s, `u`, `v` tangent vectors, `w`, `fw` weights; all are objects.
  Ragged and uniform objects use different names here, so each has its own column.
- **Backend**: the same names are the raw arrays the objects hold (`.data`), and the operations are
  plain functions.

**Weights on a Tucker tensor train**

| To do | [Frontend, ragged](#tucker-tensor-trains) | [Frontend, uniform](#uniform-tucker-tensor-trains) | [Backend, ragged](#backend-ragged) | [Backend, uniform](#backend-uniform) |
|---|---|---|---|---|
| Make weights | [`T3Weights(tucker, tt)`](#t3toolbox.experimental.weights.T3Weights) | [`UT3Weights.from_t3weights(w, n, r)`](#t3toolbox.experimental.weights.UT3Weights.from_t3weights), or [`UT3Weights(tucker, tt, masks)`](#t3toolbox.experimental.weights.UT3Weights) | a pair of tuples of vectors | two supercores and the T3's masks, or [`t3weights_to_ut3weights(w, n, r)`](#t3toolbox.experimental.weights_backend.t3weights_to_ut3weights) |
| Weights that do not fit | refused: `ValueError` | refused, masks included: `ValueError` | refused: `ValueError` | refused, masks included: `ValueError` |
| Absorb into the cores | [`t3_absorb_weights(x, w)`](#t3toolbox.experimental.weights.t3_absorb_weights) | [`ut3_absorb_weights(x, w, masks)`](#t3toolbox.experimental.weights.ut3_absorb_weights) | [`t3_absorb_weights(x, w)`](#t3toolbox.experimental.weights_backend.t3_absorb_weights) | [`ut3_absorb_weights(x, w)`](#t3toolbox.experimental.weights_backend.ut3_absorb_weights) |
| Weighted norm | [`t3_weighted_norm(x, w)`](#t3toolbox.experimental.weights.t3_weighted_norm) | [`ut3_weighted_norm(x, w, masks)`](#t3toolbox.experimental.weights.ut3_weighted_norm) | [`t3_weighted_norm(x, w)`](#t3toolbox.experimental.weights_backend.t3_weighted_norm) | [`ut3_weighted_norm(x, w)`](#t3toolbox.experimental.weights_backend.ut3_weighted_norm) |
| Weighted inner product | [`t3_weighted_inner(x, w, y, wy)`](#t3toolbox.experimental.weights.t3_weighted_inner) | [`ut3_weighted_inner(x, w, y, wy, masks, y_masks)`](#t3toolbox.experimental.weights.ut3_weighted_inner) | [`t3_weighted_inner(x, w, y, wy)`](#t3toolbox.experimental.weights_backend.t3_weighted_inner) | [`ut3_weighted_inner(x, w, y, wy)`](#t3toolbox.experimental.weights_backend.ut3_weighted_inner) |
| Reciprocal, square root | [`w.reciprocal()`](#t3toolbox.experimental.weights.T3Weights.reciprocal), [`w.sqrt()`](#t3toolbox.experimental.weights.T3Weights.sqrt) | [`w.reciprocal()`](#t3toolbox.experimental.weights.UT3Weights.reciprocal), [`w.sqrt()`](#t3toolbox.experimental.weights.UT3Weights.sqrt) | `tuple(tuple(1 / a for a in f) for f in w)`, `tuple(tuple(np.sqrt(a) for a in f) for f in w)` | [`ut3_reciprocal_weights(w)`](#t3toolbox.experimental.weights_backend.ut3_reciprocal_weights), [`ut3_sqrt_weights(w)`](#t3toolbox.experimental.weights_backend.ut3_sqrt_weights) |
| Weights of a direct sum `x.direct_sum(y)` | [`w.concatenate(wy)`](#t3toolbox.experimental.weights.T3Weights.concatenate) | [`w.concatenate(wy)`](#t3toolbox.experimental.weights.UT3Weights.concatenate), [fits `direct_sum`](#uniform-tucker-tensor-trains) | [`t3_concatenate_weights(w, wy)`](#t3toolbox.experimental.weights_backend.t3_concatenate_weights) | [`ut3_concatenate_weights(w, wy)`](#t3toolbox.experimental.weights_backend.ut3_concatenate_weights) |
| Weights of a product `x * y` | [`w.kronecker(wy)`](#t3toolbox.experimental.weights.T3Weights.kronecker) | [`w.kronecker(wy)`](#t3toolbox.experimental.weights.UT3Weights.kronecker) (no uniform product to absorb into) | [`t3_kronecker_weights(w, wy)`](#t3toolbox.experimental.weights_backend.t3_kronecker_weights) | [`ut3_kronecker_weights(w, wy)`](#t3toolbox.experimental.weights_backend.ut3_kronecker_weights) (no uniform product to absorb into) |

**Metrics on tangent vectors**

| To do | [Frontend, ragged](#tangent-vectors) | [Frontend, uniform](#uniform-tangent-vectors) | [Backend, ragged](#backend-ragged) | [Backend, uniform](#backend-uniform) |
|---|---|---|---|---|
| Metric from T3 weights | [`T3FrameWeights.from_t3weights(w)`](#t3toolbox.experimental.weights.T3FrameWeights.from_t3weights) | [`UT3FrameWeights.from_ut3weights(w)`](#t3toolbox.experimental.weights.UT3FrameWeights.from_ut3weights) | [`t3weights_to_t3frameweights(w)`](#t3toolbox.experimental.weights_backend.t3weights_to_t3frameweights) | [`ufv_weights_from_ut3_weights(w)`](#t3toolbox.experimental.weights_backend.ufv_weights_from_ut3_weights) |
| A metric that does not fit | refused, against the coordinates and the frame: `ValueError` | refused, against the coordinates, the frame and the masks: `ValueError` | refused, against the coordinates: `ValueError` | refused, against the coordinates and `masks`: `ValueError` |
| Absorb into the coordinates | [`absorb_weights(u, fw)`](#t3toolbox.experimental.weights.absorb_weights); on bare coordinates, the backend's `fv_absorb_weights(u.coordinates, fw.data)` | [`absorb_weights(u, fw, masks)`](#t3toolbox.experimental.weights.absorb_weights); on bare coordinates, the backend's `ufv_absorb_weights` | [`fv_absorb_weights(u, fw)`](#t3toolbox.experimental.weights_backend.fv_absorb_weights) | [`ufv_absorb_weights(u, masks, fw)`](#t3toolbox.experimental.weights_backend.ufv_absorb_weights) |
| Weighted norm | [`weighted_norm(u, fw)`](#t3toolbox.experimental.weights.weighted_norm) | [`weighted_norm(u, fw, masks)`](#t3toolbox.experimental.weights.weighted_norm) | [`fv_weighted_norm(u, fw, 0)`](#t3toolbox.experimental.weights_backend.fv_weighted_norm) | [`ufv_weighted_norm(u, fw, 0)`](#t3toolbox.experimental.weights_backend.ufv_weighted_norm) |
| Weighted inner product | [`weighted_inner(u, v, fw)`](#t3toolbox.experimental.weights.weighted_inner) | [`weighted_inner(u, v, fw, masks)`](#t3toolbox.experimental.weights.weighted_inner) | [`fv_weighted_inner(u, v, fw, 0)`](#t3toolbox.experimental.weights_backend.fv_weighted_inner) | [`ufv_weighted_inner(u, v, fw, 0)`](#t3toolbox.experimental.weights_backend.ufv_weighted_inner) |
| Reciprocal, square root | [`fw.reciprocal()`](#t3toolbox.experimental.weights.T3FrameWeights.reciprocal), [`fw.sqrt()`](#t3toolbox.experimental.weights.T3FrameWeights.sqrt) | [`fw.reciprocal()`](#t3toolbox.experimental.weights.UT3FrameWeights.reciprocal), [`fw.sqrt()`](#t3toolbox.experimental.weights.UT3FrameWeights.sqrt) | `tuple(tuple(1 / a for a in f) for f in fw)`, `tuple(tuple(np.sqrt(a) for a in f) for f in fw)` | [`ufv_reciprocal_weights(fw)`](#t3toolbox.experimental.weights_backend.ufv_reciprocal_weights), [`ufv_sqrt_weights(fw)`](#t3toolbox.experimental.weights_backend.ufv_sqrt_weights) |
| Concatenate, Kronecker | [`fw.concatenate(f2)`](#t3toolbox.experimental.weights.T3FrameWeights.concatenate), [`fw.kronecker(f2)`](#t3toolbox.experimental.weights.T3FrameWeights.kronecker) | [`fw.concatenate(f2)`](#t3toolbox.experimental.weights.UT3FrameWeights.concatenate), [`fw.kronecker(f2)`](#t3toolbox.experimental.weights.UT3FrameWeights.kronecker) | [`fv_concatenate_weights`](#t3toolbox.experimental.weights_backend.fv_concatenate_weights), [`fv_kronecker_weights`](#t3toolbox.experimental.weights_backend.fv_kronecker_weights) | [`ufv_concatenate_weights`](#t3toolbox.experimental.weights_backend.ufv_concatenate_weights), [`ufv_kronecker_weights`](#t3toolbox.experimental.weights_backend.ufv_kronecker_weights) |

In the backend, `0` in `fv_weighted_norm(u, fw, 0)` is the number of stack axes to keep. To
convert weights between ragged and uniform, see
[How do I convert between ragged and uniform representations?](ragged_uniform.md#weights)

## Tucker tensor trains

Complete program: [weights_t3.py](../../examples/howdoi/weights_t3.py)

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.experimental.weights as t3w

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results
```

### What a weight does

A [`T3Weights`](#t3toolbox.experimental.weights.T3Weights) holds one vector per Tucker edge (as long
as the Tucker rank) and one per TT edge, including the two boundary edges of length 1. Any vectors
of the right lengths will do:

```python
w = t3w.T3Weights(
    tucker_weights=tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks),
)
print(w.tucker_ranks, w.tt_ranks)
```

```text
(3, 5, 2) (1, 3, 2, 1)
```

Weights of other lengths do not fit, and the functions that take them refuse them:

```python
try:
    t3w.t3_absorb_weights(y, w)  # w has x's ranks, not y's
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
```

```text
ValueError: t3_absorb_weights: weights.tucker_weights[0] and x.tucker_cores[0] disagree on n[0].
```

[`t3_absorb_weights`](#t3toolbox.experimental.weights.t3_absorb_weights) multiplies the diagonals
into the cores. The result is an ordinary T3 at the same ranks, and its dense tensor is the network
with a diagonal on every internal edge:

```python
xw = t3w.t3_absorb_weights(x, w)
print(xw.tucker_ranks, xw.tt_ranks)

B, G = x.tucker_cores, x.tt_cores
a, b = w.tucker_weights, w.tt_weights
XW = np.einsum('p,piq,q,qjr,r,rks,s,i,iI,j,jJ,k,kK->IJK',
               b[0], G[0], b[1], G[1], b[2], G[2], b[3], a[0], B[0], a[1], B[1], a[2], B[2])
print(np.allclose(xw.to_dense(), XW))
```

```text
(3, 5, 2) (1, 3, 2, 1)
True
```

### Weighted norms and inner products

[`t3_weighted_norm`](#t3toolbox.experimental.weights.t3_weighted_norm) and
[`t3_weighted_inner`](#t3toolbox.experimental.weights.t3_weighted_inner) are the norm and inner
product of the absorbed T3s. Each T3 has its own weights, at its own ranks:

```python
wy = t3w.T3Weights(tuple(np.random.rand(n) + 0.5 for n in y.tucker_ranks),
                   tuple(np.random.rand(r) + 0.5 for r in y.tt_ranks))
YW = t3w.t3_absorb_weights(y, wy).to_dense()

print(np.isclose(t3w.t3_weighted_norm(x, w), np.linalg.norm(XW), atol=0))
print(np.isclose(t3w.t3_weighted_inner(x, w, y, wy), np.sum(XW * YW), atol=0))
```

```text
True
True
```

Weights that do not fit raise:

```python
try:
    t3w.t3_weighted_norm(y, w)
except ValueError as e:
    print('ValueError:', e)
```

```text
ValueError: t3_weighted_norm: weights.tucker_weights[0] and x.tucker_cores[0] disagree on n[0].
    weights.tucker_weights[0]  has shape (3,)     so n[0] = 3   [len=d, elm_shape=~C+(n[i],)]
    x.tucker_cores[0]          has shape (2, 10)  so n[0] = 2   [len=d, elm_shape=C+(n[i], N[i])]
    One set of weights for a whole stack of T3s has axes of size 1 there: T3Weights.stack((w,)) for a stack of one axis.
```

Weights act on cores, so a weighted norm depends on the representation, not only on the tensor.
Here `x2` represents the same tensor as `x`, with the Tucker basis of mode 0 in reverse order:

```python
(B0, B1, B2), (G0, G1, G2) = x.data
x2 = t3t.TuckerTensorTrain((B0[::-1], B1, B2), (G0[:, ::-1], G1, G2))
print(np.allclose(x2.to_dense(), X))
print(np.isclose(t3w.t3_weighted_norm(x2, w), t3w.t3_weighted_norm(x, w), atol=0))
```

```text
True
False
```

### Reciprocal and square root

[`reciprocal`](#t3toolbox.experimental.weights.T3Weights.reciprocal) and
[`sqrt`](#t3toolbox.experimental.weights.T3Weights.sqrt) act on every weight, entry by entry.
Absorbing the reciprocal undoes absorbing the weights, and absorbing the square root twice is
absorbing the weights once:

```python
print(np.allclose(t3w.t3_absorb_weights(xw, w.reciprocal()).to_dense(), X))

r = w.sqrt()
print(np.allclose(t3w.t3_absorb_weights(t3w.t3_absorb_weights(x, r), r).to_dense(), XW))
```

```text
True
True
```

### Weights for sums and products

The ranks of a sum add and those of an elementwise product multiply, and the weights follow.
[`concatenate`](#t3toolbox.experimental.weights.T3Weights.concatenate) gives weights for the
[`direct_sum`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.direct_sum), the sum that adds the boundary ranks too,
[`kronecker`](#t3toolbox.experimental.weights.T3Weights.kronecker) for `x * y`. Absorbing them gives
the sum or product of the absorbed T3s:

```python
ws = w.concatenate(wy)
print(ws.tt_ranks, x.direct_sum(y).tt_ranks)
print(np.allclose(t3w.t3_absorb_weights(x.direct_sum(y), ws).to_dense(), XW + YW))

wp = w.kronecker(wy)
print(wp.tt_ranks, (x * y).tt_ranks)
print(np.allclose(t3w.t3_absorb_weights(x * y, wp).to_dense(), XW * YW))
```

```text
(2, 5, 4, 2) (2, 5, 4, 2)
True
(1, 6, 4, 1) (1, 6, 4, 1)
True
```

## Tangent vectors

Complete program: [weights_tangent.py](../../examples/howdoi/weights_tangent.py)

A [`T3FrameWeights`](#t3toolbox.experimental.weights.T3FrameWeights) has four families of `d`
vectors, one for each kind of leg of the coordinates: `up` on the Tucker coordinates, and `down`,
`left`, `right` on the three legs of the TT coordinates.
[`from_t3weights`](#t3toolbox.experimental.weights.T3FrameWeights.from_t3weights) builds one from
T3 weights: `down` and `up` are the Tucker weights, `left` and `right` the TT weights without the
last and without the first edge. It fits tangent vectors at a point with minimal ranks, as here:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.experimental.weights as t3w
import t3toolbox.experimental.weights_backend as t3w_backend

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
w = t3w.T3Weights(tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
                  tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks))
fw = t3w.T3FrameWeights.from_t3weights(w)  # a metric on tangent coordinates at x
frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)              # two tangent vectors at x
v = t3t.MANIFOLD.randn(frame)

print(fw.down_ranks, fw.up_ranks, fw.left_ranks, fw.right_ranks)
try:
    t3w.absorb_weights(u, fw.concatenate(fw))  # a metric of twice the ranks does not fit
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
```

```text
(3, 5, 2) (3, 5, 2) (1, 3, 2) (3, 2, 1)
ValueError: absorb_weights: weights.down_weights[0] and v.frame.down_tucker_cores[0] disagree on nD[0].
```

### What the metric does

[`absorb_weights`](#t3toolbox.experimental.weights.absorb_weights) scales the coordinates and leaves
the frame alone. [`weighted_norm`](#t3toolbox.experimental.weights.weighted_norm) and
[`weighted_inner`](#t3toolbox.experimental.weights.weighted_inner) are the coordinate norm and inner
product of the scaled coordinates. On bare coordinates, the backend
[`fv_absorb_weights`](#t3toolbox.experimental.weights_backend.fv_absorb_weights) does the same scaling:

```python
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_operations

uw, vw = t3w.absorb_weights(u, fw), t3w.absorb_weights(v, fw)
print(np.isclose(t3w.weighted_norm(u, fw), uw.coordinate_norm(), atol=0))
print(np.isclose(t3w.weighted_inner(u, v, fw), uw.coordinate_dot(vw), atol=0))
print(cw.corewise_equal(t3w_backend.fv_absorb_weights(u.coordinates, fw.data), uw.coordinates))
```

```text
True
True
True
```

Written out, each coordinate is multiplied by the weights on its legs:

```python
total = 0.0
for V, H, dn, up, lf, rt in zip(*u.coordinates, *fw.data):
    total += np.sum((up[:, None] * V) ** 2)
    total += np.sum((lf[:, None, None] * dn[None, :, None] * rt[None, None, :] * H) ** 2)
print(np.isclose(t3w.weighted_norm(u, fw), np.sqrt(total), atol=0))
```

```text
True
```

With all weights equal to one, the weighted norm is the norm of the tangent vector:

```python
ones = t3w.T3FrameWeights(*(tuple(np.ones_like(a) for a in f) for f in fw.data))
print(np.isclose(t3w.weighted_norm(u, ones), np.linalg.norm(u.to_dense()), atol=0))
```

```text
True
```

The absorbed vector `uw` is a tangent vector at the same point, but it is no longer gauged, so its
coordinate norm is not the norm of its tensor (which
[`MANIFOLD.norm`](#t3toolbox.manifold.ManifoldGeometry.norm) gives).
[`gauged`](#t3toolbox.tangent_vectors.T3Tangent.gauged) gauges it again without changing the
vector:

```python
print(uw.is_gauged(), uw.gauged().is_gauged())
```

```text
False True
```

## Stacked weights

Complete program: [weights_stacked.py](../../examples/howdoi/weights_stacked.py)

Weights on a stacked T3 have the same stack, and give one number per element:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.experimental.weights as t3w
import t3toolbox.experimental.weights_backend as t3w_backend

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
ws = t3w.T3Weights(tuple(np.random.rand(2, n) + 0.5 for n in xs.tucker_ranks),
                   tuple(np.random.rand(2, r) + 0.5 for r in xs.tt_ranks))
print(ws.stack_shape, t3w.t3_weighted_norm(xs, ws).shape)

x1 = xs.unstack()[1]
print(np.isclose(t3w.t3_weighted_norm(xs, ws)[1], t3w.t3_weighted_norm(x1, ws.unstack()[1]), atol=0))
```

```text
(2,) (2,)
True
```

One set of weights for every element of the stack has an axis of size 1 there. Weights with no stack are refused:

```python
w1 = ws.unstack()[1]
w_all = t3w.T3Weights.stack((w1,))  # stack shape (1,)
print(t3w.t3_weighted_norm(xs, w_all).shape)
print(np.isclose(t3w.t3_weighted_norm(xs, w_all)[0], t3w.t3_weighted_norm(xs.unstack()[0], w1), atol=0))
```

```text
(2,)
True
```

A metric on tangent vectors is one per base point. It has the frame stack `C`, not the stack
`K + C` of the coordinates, and it applies to all `K` vectors at its base point. A metric with
no stack is refused at a stacked frame:

```python
frame = t3t.MANIFOLD.base_point(xs).frame                  # C = (2,)
fw = t3w.T3FrameWeights.from_t3weights(ws)
u = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(3,))  # K = (3,)
print(frame.stack_shape, fw.stack_shape, u.stack_shape)
print(t3w.weighted_norm(u, fw).shape)

u1 = u.unstack_frame()[1]                        # the three vectors at base point 1
print(np.allclose(t3w.weighted_norm(u, fw)[:, 1], t3w.weighted_norm(u1, fw.unstack()[1])))

try:
    t3w.weighted_norm(u, fw.unstack()[1])
except ValueError:
    print('an unstacked metric raises ValueError')
```

```text
(2,) (2,) (3, 2)
(3, 2)
True
an unstacked metric raises ValueError
```

A metric with the stack `K + C` would weight the vectors at one base point differently. It fits the
coordinates, but not the frame. The tangent methods check the metric against the frame. The backend `fv_absorb_weights` on bare coordinates
has no frame to check against, and accepts it:

```python
from t3toolbox.backend.algebra import fv_operations

fw_kc = t3w.T3FrameWeights(*(tuple(np.stack([a, a, a]) for a in f) for f in fw.data))
try:
    t3w.weighted_norm(u, fw_kc)
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
print(t3w_backend.fv_absorb_weights(u.coordinates, fw_kc.data)[0][0].shape[:-2])
```

```text
ValueError: weighted_norm: weights.down_weights[0] and v.frame.down_tucker_cores[0] disagree on the number of axes of C.
(3, 2)
```

[Batching and stacking](../batching_and_stacking.md) explains the two stacks.

## Uniform objects

Complete program: [weights_uniform.py](../../examples/howdoi/weights_uniform.py)

### Uniform Tucker tensor trains

[`UT3Weights`](#t3toolbox.experimental.weights.UT3Weights) pads the weights like the uniform
T3 they weight. It holds its masks itself, and they must be those of the T3.
[`UT3Weights.from_t3weights`](#t3toolbox.experimental.weights.UT3Weights.from_t3weights)
converts ragged weights. The functions are the ragged ones with `ut3_` in front and the masks of the T3 at the end, and they agree with
them:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3
import t3toolbox.experimental.weights as t3w

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
w = t3w.T3Weights(tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
                  tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks))
wy = t3w.T3Weights(tuple(np.random.rand(n) + 0.5 for n in y.tucker_ranks),
                   tuple(np.random.rand(r) + 0.5 for r in y.tt_ranks))

(ux, masks), (uy, y_masks) = ut3.from_t3(x), ut3.from_t3(y)
uw, uwy = t3w.UT3Weights.from_t3weights(w), t3w.UT3Weights.from_t3weights(wy)
print(uw)
print(np.allclose(ut3.to_dense(t3w.ut3_absorb_weights(ux, uw, masks), masks), t3w.t3_absorb_weights(x, w).to_dense()))
print(np.isclose(t3w.ut3_weighted_norm(ux, uw, masks), t3w.t3_weighted_norm(x, w), atol=0))
print(np.isclose(t3w.ut3_weighted_inner(ux, uw, uy, uwy, masks, y_masks), t3w.t3_weighted_inner(x, w, y, wy), atol=0))
```

```text
UT3Weights(d=3, n=5, r=3)
True
True
True
```

The uniform `direct_sum` concatenates the ranks and the masks, the boundary ones included, so concatenated
weights fit it. `kronecker` exists, but there is no uniform elementwise product for its weights
to fit:

```python
us, s_masks = ux.direct_sum(uy), masks.direct_sum(y_masks)
print(uw.concatenate(uwy).tt_ranks.tolist(), s_masks.tt_ranks.tolist())
print(np.allclose(ut3.to_dense(t3w.ut3_absorb_weights(us, uw.concatenate(uwy), s_masks), s_masks),
                  t3w.t3_absorb_weights(x.direct_sum(y), w.concatenate(wy)).to_dense()))
```

```text
[2, 5, 4, 2] [2, 5, 4, 2]
True
```

### The padding

The weights must have the same padded sizes and masks as the T3. By default `from_t3weights` pads
tightly, so it does not fit a T3 padded above its ranks. Pass `n` and `r`:

```python
upad, pad_masks = ut3.from_t3(x, n=8, r=6)
print(upad, t3w.UT3Weights.from_t3weights(w))
try:
    t3w.ut3_weighted_norm(upad, t3w.UT3Weights.from_t3weights(w), pad_masks)
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])

uwpad = t3w.UT3Weights.from_t3weights(w, n=upad.n, r=upad.r)
print(uwpad, np.isclose(t3w.ut3_weighted_norm(upad, uwpad, pad_masks), t3w.t3_weighted_norm(x, w)))
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=8, r=6) UT3Weights(d=3, n=5, r=3)
ValueError: ut3_weighted_norm: weights.tucker_weight_supercore and x.tucker_supercore disagree on the padded width n.
UT3Weights(d=3, n=8, r=6) True
```

The padding holds zeros. Use [`reciprocal`](#t3toolbox.experimental.weights.UT3Weights.reciprocal),
which keeps them zero, rather than dividing the supercores yourself, which turns them into `inf`:

```python
inv = uwpad.reciprocal()
print(np.isfinite(inv.tucker_weight_supercore).all())
with np.errstate(divide='ignore'):
    print(np.isinf(1.0 / uwpad.tucker_weight_supercore).any())
print(np.isclose(t3w.ut3_weighted_norm(upad, inv, pad_masks), t3w.t3_weighted_norm(x, w.reciprocal()), atol=0))
```

```text
True
True
True
```

### Uniform tangent vectors

[`UT3FrameWeights.from_ut3weights`](#t3toolbox.experimental.weights.UT3FrameWeights.from_ut3weights)
builds the metric, and the functions are those of the ragged layer, with the masks of the frame at the end:

```python
ufw = t3w.UT3FrameWeights.from_ut3weights(uw)
p, f_masks = ut3.MANIFOLD.base_point(ux, masks)
uu = ut3.MANIFOLD.randn(p.frame, f_masks)
print(ufw)
print(np.isclose(t3w.weighted_norm(uu, ufw, f_masks),
                 ut3.tangent_coordinate_norm(t3w.absorb_weights(uu, ufw, f_masks), f_masks), atol=0))

fw = t3w.T3FrameWeights.from_t3weights(w)  # the same metric, ragged
print(np.isclose(t3w.weighted_norm(uu, ufw, f_masks), t3w.weighted_norm(ut3.to_t3tangent(uu, f_masks), fw), atol=0))
```

```text
UT3FrameWeights(d=3, nD=5, nU=5, rL=3, rR=3)
True
True
```

## Backend: ragged

Complete program: [weights_backend.py](../../examples/howdoi/weights_backend.py)

T3 weights are `(tucker_weights, tt_weights)`, two tuples of vectors. The functions are in
[`t3_operations`](#t3toolbox.backend.algebra.t3_operations) and [`t3_linalg`](#t3toolbox.backend.algebra.t3_linalg):

```python
import numpy as np
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_conversions, fv_operations, t3_constructors, t3_linalg, t3_operations, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
import t3toolbox.experimental.weights_backend as t3w_backend

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3_constructors.t3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
w = (tuple(np.random.rand(n) + 0.5 for n in (3, 5, 2)), tuple(np.random.rand(r) + 0.5 for r in (1, 3, 2, 1)))
wy = (tuple(np.random.rand(n) + 0.5 for n in (2, 3, 2)), tuple(np.random.rand(r) + 0.5 for r in (1, 2, 2, 1)))
XW = t3_to_dense(t3w_backend.t3_absorb_weights(x, w))
YW = t3_to_dense(t3w_backend.t3_absorb_weights(y, wy))

try:
    t3w_backend.t3_absorb_weights(y, w)  # w has x's ranks, not y's
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
print(np.isclose(t3w_backend.t3_weighted_norm(x, w), np.linalg.norm(XW), atol=0))
print(np.isclose(t3w_backend.t3_weighted_inner(x, w, y, wy), np.sum(XW * YW), atol=0))

inv = tuple(tuple(1 / a for a in f) for f in w)  # the reciprocal
print(np.allclose(t3_to_dense(t3w_backend.t3_absorb_weights(t3w_backend.t3_absorb_weights(x, w), inv)),
                  t3_to_dense(x)))

ws = t3w_backend.t3_concatenate_weights(w, wy)
print(np.allclose(t3_to_dense(t3w_backend.t3_absorb_weights(t3_linalg.t3_direct_sum(x, y), ws)), XW + YW))
wp = t3w_backend.t3_kronecker_weights(w, wy)
print(np.allclose(t3_to_dense(t3w_backend.t3_absorb_weights(t3_linalg.t3_mult(x, y), wp)), XW * YW))
```

```text
ValueError: t3_absorb_weights: weights.tucker_weights[0] and x0.tucker_cores[0] disagree on n[0].
True
True
True
True
True
```

A metric is `(down, up, left, right)`, four tuples of vectors. The functions are in
[`fv_operations`](#t3toolbox.backend.algebra.fv_operations). They do not check that the metric belongs to
the frame:

```python
frame = fv_conversions.t3_orthogonal_representations(x)[0]
fw = t3w_backend.t3weights_to_t3frameweights(w)
shapes = fv_operations.fv_coordinate_shapes(frame)
u = tv_operations.tv_orthogonal_gauge_projection(frame, fv_operations.fv_coordinates_randn(shapes))
v = tv_operations.tv_orthogonal_gauge_projection(frame, fv_operations.fv_coordinates_randn(shapes))

uw, vw = t3w_backend.fv_absorb_weights(u, fw), t3w_backend.fv_absorb_weights(v, fw)
print(np.isclose(t3w_backend.fv_weighted_norm(u, fw, 0), cw.corewise_norm(uw), atol=0))  # 0: no stack axes
print(np.isclose(t3w_backend.fv_weighted_inner(u, v, fw, 0), cw.corewise_dot(uw, vw), atol=0))
```

```text
True
True
```

## Backend: uniform

Complete program: [weights_backend_uniform.py](../../examples/howdoi/weights_backend_uniform.py)

Uniform T3 weights are `(tucker_weights, tt_weights, masks)`: two supercores of shapes `(d, n)` and
`(d + 1, r)`, and the masks of the T3 they weight, which have the same shapes. Keep the padding
zero. The functions are in [`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations) and
[`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg). They refuse weights whose masks differ from the T3's,
which the padded shapes alone would not show:

```python
import numpy as np
from t3toolbox.backend.algebra import (ufv_conversions, ufv_masking, ufv_operations, ut3_constructors, ut3_linalg,
                                       ut3_masking, ut3_operations, utv_operations)
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks
import t3toolbox.experimental.weights_backend as t3w_backend

np.random.seed(0)
shape = (10, 11, 12)
cores_x, masks_x = ut3_constructors.ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1))
cores_y, masks_y = ut3_constructors.ut3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))
x, y = (*cores_x, shape, masks_x), (*cores_y, shape, masks_y)  # the functions of weights take these four together

def random_weights(t):  # positive on the real slots, zero in the padding
    tucker_mask, tt_mask = t[3]
    return ((np.random.rand(*tucker_mask.shape) + 0.5) * tucker_mask,
            (np.random.rand(*tt_mask.shape) + 0.5) * tt_mask, t[3])

def dense(x):  # the tensor of raw data x
    return ut3_to_dense(ut3_apply_masks(x[:2], x[2], x[3]), x[2])

w, wy = random_weights(x), random_weights(y)
XW = dense(t3w_backend.ut3_absorb_weights(x, w))
YW = dense(t3w_backend.ut3_absorb_weights(y, wy))

print(w[0].shape, w[1].shape)
tucker_mask = w[2][0].copy()
tucker_mask[2, -1] = True  # mode 2 has Tucker rank 2: claim a padded slot as real
try:
    t3w_backend.ut3_absorb_weights(x, (w[0], w[1], (tucker_mask, w[2][1])))
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
print(np.isclose(t3w_backend.ut3_weighted_norm(x, w), np.linalg.norm(XW), atol=0))
print(np.isclose(t3w_backend.ut3_weighted_inner(x, w, y, wy), np.sum(XW * YW), atol=0))

inv = t3w_backend.ut3_reciprocal_weights(w)  # the padding stays zero
print(np.allclose(dense(t3w_backend.ut3_absorb_weights(t3w_backend.ut3_absorb_weights(x, w), inv)),
                  dense(x)))

# the direct sum: every rank adds, the boundary TT ranks too, as in the weights
xy = (*ut3_linalg.ut3_direct_sum(cores_x, cores_y), shape, ut3_masking.ut3_direct_sum_masks(masks_x, masks_y))
ws = t3w_backend.ut3_concatenate_weights(w, wy)
print(np.allclose(dense(t3w_backend.ut3_absorb_weights(xy, ws)), XW + YW))

wp = t3w_backend.ut3_kronecker_weights(w, wy)  # ranks multiply; no uniform product to absorb into
print(wp[2][0].sum(axis=-1).tolist())             # the Tucker ranks, from the mask
```

```text
(3, 5) (4, 3)
ValueError: ut3_absorb_weights: weights.masks.tucker_edge_mask and x.masks.tucker_edge_mask disagree on the mask mn[2]: which slots are real.
True
True
True
True
[6, 15, 4]
```

A uniform metric is `(down, up, left, right, masks)`. The functions are in
[`ufv_operations`](#t3toolbox.backend.algebra.ufv_operations), except the weighted norm and inner product,
which are in [`utv_operations`](#t3toolbox.backend.algebra.utv_operations); they take the coordinates with the
masks they are read through, [`ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks)
of the frame's. Fill the coordinates' supercores with random numbers and gauge them, as on the
[tangent vectors page](tangent_vectors.md#backend-uniform-frames-and-coordinates):

```python
frame, frame_masks, _ = ufv_conversions.ut3_orthogonal_representations(cores_x, shape, masks_x)
masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through
fw = t3w_backend.ufv_weights_from_ut3_weights(w)

def randn_gauged():
    g = tuple(np.random.randn(*s) for s in ufv_operations.ufv_coordinate_shapes(frame))
    return utv_operations.utv_orthogonal_gauge_projection(frame, g, shape, frame_masks)

u, v = randn_gauged(), randn_gauged()
uw, vw = t3w_backend.ufv_absorb_weights(u, masks, fw), t3w_backend.ufv_absorb_weights(v, masks, fw)
print(np.isclose(t3w_backend.ufv_weighted_norm(u, shape, masks, fw, 0),
                 utv_operations.utv_corewise_inner(uw, uw, shape, masks, 0) ** 0.5, atol=0))
print(np.isclose(t3w_backend.ufv_weighted_inner(u, v, shape, masks, fw, 0),
                 utv_operations.utv_corewise_inner(uw, vw, shape, masks, 0), atol=0))
```

```text
True
True
```

## See also

- [Edge weighting](../weighting.md): the design of both kinds of weights, and weights built from
  singular values.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md#weights)
- [How do I work with tangent vectors?](tangent_vectors.md): frames, the gauge, `gauged`.
- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md): the sums and products whose
  weights `concatenate` and `kronecker` give.
- [How do I work with stacked objects?](stacking.md)
- [Batching and stacking](../batching_and_stacking.md): the frame stack `C` and the tangent stack `K`.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`T3Weights`](#t3toolbox.experimental.weights.T3Weights):
[`tucker_weights`](#t3toolbox.experimental.weights.T3Weights.tucker_weights),
[`tt_weights`](#t3toolbox.experimental.weights.T3Weights.tt_weights),
[`tucker_ranks`](#t3toolbox.experimental.weights.T3Weights.tucker_ranks),
[`tt_ranks`](#t3toolbox.experimental.weights.T3Weights.tt_ranks),
[`stack_shape`](#t3toolbox.experimental.weights.T3Weights.stack_shape),
[`reciprocal`](#t3toolbox.experimental.weights.T3Weights.reciprocal),
[`sqrt`](#t3toolbox.experimental.weights.T3Weights.sqrt),
[`concatenate`](#t3toolbox.experimental.weights.T3Weights.concatenate),
[`kronecker`](#t3toolbox.experimental.weights.T3Weights.kronecker),
[`unstack`](#t3toolbox.experimental.weights.T3Weights.unstack).
Functions: [`t3_absorb_weights`](#t3toolbox.experimental.weights.t3_absorb_weights),
[`t3_weighted_norm`](#t3toolbox.experimental.weights.t3_weighted_norm),
[`t3_weighted_inner`](#t3toolbox.experimental.weights.t3_weighted_inner)

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`tucker_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`unstack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.unstack),
[`direct_sum`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.direct_sum),
[`*`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__mul__)

[`T3FrameWeights`](#t3toolbox.experimental.weights.T3FrameWeights):
[`from_t3weights`](#t3toolbox.experimental.weights.T3FrameWeights.from_t3weights),
[`data`](#t3toolbox.experimental.weights.T3FrameWeights.data),
[`down_ranks`](#t3toolbox.experimental.weights.T3FrameWeights.down_ranks),
[`up_ranks`](#t3toolbox.experimental.weights.T3FrameWeights.up_ranks),
[`left_ranks`](#t3toolbox.experimental.weights.T3FrameWeights.left_ranks),
[`right_ranks`](#t3toolbox.experimental.weights.T3FrameWeights.right_ranks),
[`stack_shape`](#t3toolbox.experimental.weights.T3FrameWeights.stack_shape),
[`reciprocal`](#t3toolbox.experimental.weights.T3FrameWeights.reciprocal),
[`sqrt`](#t3toolbox.experimental.weights.T3FrameWeights.sqrt),
[`concatenate`](#t3toolbox.experimental.weights.T3FrameWeights.concatenate),
[`kronecker`](#t3toolbox.experimental.weights.T3FrameWeights.kronecker),
[`unstack`](#t3toolbox.experimental.weights.T3FrameWeights.unstack).
Functions: [`fv_absorb_weights`](#t3toolbox.experimental.weights_backend.fv_absorb_weights).

[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent):
[`absorb_weights`](#t3toolbox.experimental.weights.absorb_weights),
[`weighted_norm`](#t3toolbox.experimental.weights.weighted_norm),
[`weighted_inner`](#t3toolbox.experimental.weights.weighted_inner),
[`coordinate_norm`](#t3toolbox.tangent_vectors.T3Tangent.coordinate_norm),
[`coordinate_dot`](#t3toolbox.tangent_vectors.T3Tangent.coordinate_dot),
[`is_gauged`](#t3toolbox.tangent_vectors.T3Tangent.is_gauged),
[`to_dense`](#t3toolbox.tangent_vectors.T3Tangent.to_dense),
[`coordinates`](#t3toolbox.tangent_vectors.T3Tangent.coordinates),
[`stack_shape`](#t3toolbox.tangent_vectors.T3Tangent.stack_shape),
[`unstack_frame`](#t3toolbox.tangent_vectors.T3Tangent.unstack_frame).
[`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`inner`](#t3toolbox.manifold.ManifoldGeometry.inner),
[`norm`](#t3toolbox.manifold.ManifoldGeometry.norm),
[`gauged`](#t3toolbox.tangent_vectors.T3Tangent.gauged)

Uniform. [`t3toolbox.uniform`](#t3toolbox.uniform):
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense),
[`tangent_coordinate_norm`](#t3toolbox.uniform.tangent_vectors.tangent_coordinate_norm),
[`to_t3tangent`](#t3toolbox.uniform.tangent_vectors.to_t3tangent).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`direct_sum`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.direct_sum).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`direct_sum`](#t3toolbox.uniform.masks.UT3Masks.direct_sum).
[`ut3.MANIFOLD`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry):
[`base_point`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point),
[`randn`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.randn).
[`UT3Weights`](#t3toolbox.experimental.weights.UT3Weights):
[`from_t3weights`](#t3toolbox.experimental.weights.UT3Weights.from_t3weights),
[`reciprocal`](#t3toolbox.experimental.weights.UT3Weights.reciprocal),
[`sqrt`](#t3toolbox.experimental.weights.UT3Weights.sqrt),
[`concatenate`](#t3toolbox.experimental.weights.UT3Weights.concatenate),
[`kronecker`](#t3toolbox.experimental.weights.UT3Weights.kronecker),
[`tt_ranks`](#t3toolbox.experimental.weights.UT3Weights.tt_ranks),
[`tucker_weight_supercore`](#t3toolbox.experimental.weights.UT3Weights.tucker_weight_supercore).
Functions: [`ut3_absorb_weights`](#t3toolbox.experimental.weights.ut3_absorb_weights),
[`ut3_weighted_norm`](#t3toolbox.experimental.weights.ut3_weighted_norm),
[`ut3_weighted_inner`](#t3toolbox.experimental.weights.ut3_weighted_inner).
[`UT3FrameWeights`](#t3toolbox.experimental.weights.UT3FrameWeights):
[`from_ut3weights`](#t3toolbox.experimental.weights.UT3FrameWeights.from_ut3weights),
[`reciprocal`](#t3toolbox.experimental.weights.UT3FrameWeights.reciprocal),
[`sqrt`](#t3toolbox.experimental.weights.UT3FrameWeights.sqrt),
[`concatenate`](#t3toolbox.experimental.weights.UT3FrameWeights.concatenate),
[`kronecker`](#t3toolbox.experimental.weights.UT3FrameWeights.kronecker).
Tangent vectors: [`absorb_weights`](#t3toolbox.experimental.weights.absorb_weights),
[`weighted_norm`](#t3toolbox.experimental.weights.weighted_norm),
[`weighted_inner`](#t3toolbox.experimental.weights.weighted_inner)

Backend, ragged. [`t3_operations`](#t3toolbox.backend.algebra.t3_operations):
[`t3_absorb_weights`](#t3toolbox.experimental.weights_backend.t3_absorb_weights),
[`t3_concatenate_weights`](#t3toolbox.experimental.weights_backend.t3_concatenate_weights),
[`t3_kronecker_weights`](#t3toolbox.experimental.weights_backend.t3_kronecker_weights).
[`t3_linalg`](#t3toolbox.backend.algebra.t3_linalg):
[`t3_weighted_norm`](#t3toolbox.experimental.weights_backend.t3_weighted_norm),
[`t3_weighted_inner`](#t3toolbox.experimental.weights_backend.t3_weighted_inner),
[`t3_direct_sum`](#t3toolbox.backend.algebra.t3_linalg.t3_direct_sum),
[`t3_mult`](#t3toolbox.backend.algebra.t3_linalg.t3_mult).
[`t3_constructors.t3_corewise_randn`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn).
[`fv_conversions.t3_orthogonal_representations`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations).
[`fv_operations`](#t3toolbox.backend.algebra.fv_operations):
[`t3weights_to_t3frameweights`](#t3toolbox.experimental.weights_backend.t3weights_to_t3frameweights),
[`fv_absorb_weights`](#t3toolbox.experimental.weights_backend.fv_absorb_weights),
[`fv_weighted_norm`](#t3toolbox.experimental.weights_backend.fv_weighted_norm),
[`fv_weighted_inner`](#t3toolbox.experimental.weights_backend.fv_weighted_inner),
[`fv_concatenate_weights`](#t3toolbox.experimental.weights_backend.fv_concatenate_weights),
[`fv_kronecker_weights`](#t3toolbox.experimental.weights_backend.fv_kronecker_weights),
[`fv_coordinate_shapes`](#t3toolbox.backend.algebra.fv_operations.fv_coordinate_shapes),
[`fv_coordinates_randn`](#t3toolbox.backend.algebra.fv_operations.fv_coordinates_randn).
[`tv_operations.tv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_orthogonal_gauge_projection).
[`corewise`](#t3toolbox.backend.base.corewise):
[`corewise_norm`](#t3toolbox.backend.base.corewise.corewise_norm),
[`corewise_dot`](#t3toolbox.backend.base.corewise.corewise_dot)

Backend, uniform. [`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_absorb_weights`](#t3toolbox.experimental.weights_backend.ut3_absorb_weights),
[`ut3_reciprocal_weights`](#t3toolbox.experimental.weights_backend.ut3_reciprocal_weights),
[`ut3_sqrt_weights`](#t3toolbox.experimental.weights_backend.ut3_sqrt_weights),
[`ut3_concatenate_weights`](#t3toolbox.experimental.weights_backend.ut3_concatenate_weights),
[`ut3_kronecker_weights`](#t3toolbox.experimental.weights_backend.ut3_kronecker_weights).
[`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg):
[`ut3_weighted_norm`](#t3toolbox.experimental.weights_backend.ut3_weighted_norm),
[`ut3_weighted_inner`](#t3toolbox.experimental.weights_backend.ut3_weighted_inner),
[`ut3_direct_sum`](#t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`ut3_direct_sum_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_direct_sum_masks).
[`ut3_constructors.ut3_corewise_randn`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn).
[`ut3_conversions.t3weights_to_ut3weights`](#t3toolbox.experimental.weights_backend.t3weights_to_ut3weights).
[`ufv_conversions.ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations),
[`ufv_masking.ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks),
[`ufv_operations.ufv_coordinate_shapes`](#t3toolbox.backend.algebra.ufv_operations.ufv_coordinate_shapes).
[`ufv_operations`](#t3toolbox.backend.algebra.ufv_operations):
[`ufv_weights_from_ut3_weights`](#t3toolbox.experimental.weights_backend.ufv_weights_from_ut3_weights),
[`ufv_absorb_weights`](#t3toolbox.experimental.weights_backend.ufv_absorb_weights),
[`ufv_reciprocal_weights`](#t3toolbox.experimental.weights_backend.ufv_reciprocal_weights),
[`ufv_sqrt_weights`](#t3toolbox.experimental.weights_backend.ufv_sqrt_weights),
[`ufv_concatenate_weights`](#t3toolbox.experimental.weights_backend.ufv_concatenate_weights),
[`ufv_kronecker_weights`](#t3toolbox.experimental.weights_backend.ufv_kronecker_weights).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`ufv_weighted_norm`](#t3toolbox.experimental.weights_backend.ufv_weighted_norm),
[`ufv_weighted_inner`](#t3toolbox.experimental.weights_backend.ufv_weighted_inner),
[`utv_corewise_inner`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner),
[`utv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection)
