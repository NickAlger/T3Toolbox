# How do I weight a Tucker tensor train or a tangent vector?

[← All "How do I ...?" pages](index.md)

An edge weight is a diagonal matrix placed on an internal edge of the network, stored as its
diagonal, one vector per edge. There are two kinds. A [`T3Weights`](#t3toolbox.tucker_tensor_train.T3Weights)
weights the edges of a Tucker tensor train (T3): absorbing it into the cores gives a new T3, and the
weighted norm is the norm of that T3. A [`T3FrameWeights`](#t3toolbox.frame_variations_format.T3FrameWeights)
is a diagonal metric on the coordinates (the variations) of a tangent vector. Both act on cores, so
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
| Make weights | [`T3Weights(tucker, tt)`](#t3toolbox.tucker_tensor_train.T3Weights) | [`UT3Weights.from_t3weights(w, n, r)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.from_t3weights), or [`UT3Weights(tucker, tt, masks)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights) | a pair of tuples of vectors | two supercores and the T3's masks, or [`t3weights_to_ut3weights(w, n, r)`](#t3toolbox.backend.algebra.ut3_conversions.t3weights_to_ut3weights) |
| Check that they fit | [`w.is_consistent_with(x)`](#t3toolbox.tucker_tensor_train.T3Weights.is_consistent_with) | [`w.is_consistent_with(x)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.is_consistent_with) | [`t3_weights_consistent(x, w)`](#t3toolbox.backend.algebra.t3_operations.t3_weights_consistent) | [`ut3_weights_consistent(x, w)`](#t3toolbox.backend.algebra.ut3_operations.ut3_weights_consistent) |
| Absorb into the cores | [`t3_absorb_weights(x, w)`](#t3toolbox.tucker_tensor_train.t3_absorb_weights) | [`ut3_absorb_weights(x, w)`](#t3toolbox.uniform_tucker_tensor_train.ut3_absorb_weights) | [`t3_absorb_weights(x, w)`](#t3toolbox.backend.algebra.t3_operations.t3_absorb_weights) | [`ut3_absorb_weights(x, w)`](#t3toolbox.backend.algebra.ut3_operations.ut3_absorb_weights) |
| Weighted norm | [`t3_weighted_norm(x, w)`](#t3toolbox.tucker_tensor_train.t3_weighted_norm) | [`ut3_weighted_norm(x, w)`](#t3toolbox.uniform_tucker_tensor_train.ut3_weighted_norm) | [`t3_weighted_norm(x, w)`](#t3toolbox.backend.algebra.t3_linalg.t3_weighted_norm) | [`ut3_weighted_norm(x, w)`](#t3toolbox.backend.algebra.ut3_linalg.ut3_weighted_norm) |
| Weighted inner product | [`t3_weighted_inner(x, w, y, wy)`](#t3toolbox.tucker_tensor_train.t3_weighted_inner) | [`ut3_weighted_inner(x, w, y, wy)`](#t3toolbox.uniform_tucker_tensor_train.ut3_weighted_inner) | [`t3_weighted_inner(x, w, y, wy)`](#t3toolbox.backend.algebra.t3_linalg.t3_weighted_inner) | [`ut3_weighted_inner(x, w, y, wy)`](#t3toolbox.backend.algebra.ut3_linalg.ut3_weighted_inner) |
| Reciprocal, square root | [`w.reciprocal()`](#t3toolbox.tucker_tensor_train.T3Weights.reciprocal), [`w.sqrt()`](#t3toolbox.tucker_tensor_train.T3Weights.sqrt) | [`w.reciprocal()`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.reciprocal), [`w.sqrt()`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.sqrt) | `tuple(tuple(1 / a for a in f) for f in w)`, `tuple(tuple(np.sqrt(a) for a in f) for f in w)` | [`ut3_reciprocal_weights(w)`](#t3toolbox.backend.algebra.ut3_operations.ut3_reciprocal_weights), [`ut3_sqrt_weights(w)`](#t3toolbox.backend.algebra.ut3_operations.ut3_sqrt_weights) |
| Weights of a sum `x + y` | [`w.concatenate(wy)`](#t3toolbox.tucker_tensor_train.T3Weights.concatenate) | [`w.concatenate(wy)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.concatenate), [fits `ut3_add`, not `+`](#uniform-tucker-tensor-trains) | [`t3_concatenate_weights(w, wy)`](#t3toolbox.backend.algebra.t3_operations.t3_concatenate_weights) | [`ut3_concatenate_weights(w, wy)`](#t3toolbox.backend.algebra.ut3_operations.ut3_concatenate_weights) |
| Weights of a product `x * y` | [`w.kronecker(wy)`](#t3toolbox.tucker_tensor_train.T3Weights.kronecker) | [`w.kronecker(wy)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.kronecker) (no uniform product to absorb into) | [`t3_kronecker_weights(w, wy)`](#t3toolbox.backend.algebra.t3_operations.t3_kronecker_weights) | [`ut3_kronecker_weights(w, wy)`](#t3toolbox.backend.algebra.ut3_operations.ut3_kronecker_weights) (no uniform product to absorb into) |

**Metrics on tangent vectors**

| To do | [Frontend, ragged](#tangent-vectors) | [Frontend, uniform](#uniform-tangent-vectors) | [Backend, ragged](#backend-ragged) | [Backend, uniform](#backend-uniform) |
|---|---|---|---|---|
| Metric from T3 weights | [`T3FrameWeights.from_t3weights(w)`](#t3toolbox.frame_variations_format.T3FrameWeights.from_t3weights) | [`UT3FrameWeights.from_ut3weights(w)`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.from_ut3weights) | [`t3weights_to_t3frameweights(w)`](#t3toolbox.backend.algebra.fv_operations.t3weights_to_t3frameweights) | [`ufv_weights_from_ut3_weights(w)`](#t3toolbox.backend.algebra.ufv_operations.ufv_weights_from_ut3_weights) |
| Check that it fits | [`fw.is_consistent_with(u)`](#t3toolbox.frame_variations_format.T3FrameWeights.is_consistent_with); against the frame, `u.weighted_norm(fw)` raises | [`fw.is_consistent_with(u)`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.is_consistent_with); against the frame, [`check_ufw_pair(frame, fw)`](#t3toolbox.uniform_frame_variations_format.check_ufw_pair) (raises) | [`fv_weights_consistent(u, fw)`](#t3toolbox.backend.algebra.fv_operations.fv_weights_consistent) | [`ufv_weights_consistent(u, fw)`](#t3toolbox.backend.algebra.ufv_operations.ufv_weights_consistent) |
| Absorb into the coordinates | [`u.absorb_weights(fw)`](#t3toolbox.frame_variations_format.T3Tangent.absorb_weights); on bare coordinates, the backend's `fv_absorb_weights(u.coordinates, fw.data)` | [`u.absorb_weights(fw)`](#t3toolbox.uniform_manifold.UT3Tangent.absorb_weights); on bare variations, [`ufv_absorb_weights(u.variations, fw)`](#t3toolbox.uniform_frame_variations_format.ufv_absorb_weights) | [`fv_absorb_weights(u, fw)`](#t3toolbox.backend.algebra.fv_operations.fv_absorb_weights) | [`ufv_absorb_weights(u, fw)`](#t3toolbox.backend.algebra.ufv_operations.ufv_absorb_weights) |
| Weighted norm | [`u.weighted_norm(fw)`](#t3toolbox.frame_variations_format.T3Tangent.weighted_norm) | [`u.weighted_norm(fw)`](#t3toolbox.uniform_manifold.UT3Tangent.weighted_norm) | [`fv_weighted_norm(u, fw, 0)`](#t3toolbox.backend.algebra.fv_operations.fv_weighted_norm) | [`ufv_weighted_norm(u, fw, 0)`](#t3toolbox.backend.algebra.utv_operations.ufv_weighted_norm) |
| Weighted inner product | [`u.weighted_inner(v, fw)`](#t3toolbox.frame_variations_format.T3Tangent.weighted_inner) | [`u.weighted_inner(v, fw)`](#t3toolbox.uniform_manifold.UT3Tangent.weighted_inner) | [`fv_weighted_inner(u, v, fw, 0)`](#t3toolbox.backend.algebra.fv_operations.fv_weighted_inner) | [`ufv_weighted_inner(u, v, fw, 0)`](#t3toolbox.backend.algebra.utv_operations.ufv_weighted_inner) |
| Reciprocal, square root | [`fw.reciprocal()`](#t3toolbox.frame_variations_format.T3FrameWeights.reciprocal), [`fw.sqrt()`](#t3toolbox.frame_variations_format.T3FrameWeights.sqrt) | [`fw.reciprocal()`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.reciprocal), [`fw.sqrt()`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.sqrt) | `tuple(tuple(1 / a for a in f) for f in fw)`, `tuple(tuple(np.sqrt(a) for a in f) for f in fw)` | [`ufv_reciprocal_weights(fw)`](#t3toolbox.backend.algebra.ufv_operations.ufv_reciprocal_weights), [`ufv_sqrt_weights(fw)`](#t3toolbox.backend.algebra.ufv_operations.ufv_sqrt_weights) |
| Concatenate, Kronecker | [`fw.concatenate(f2)`](#t3toolbox.frame_variations_format.T3FrameWeights.concatenate), [`fw.kronecker(f2)`](#t3toolbox.frame_variations_format.T3FrameWeights.kronecker) | [`fw.concatenate(f2)`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.concatenate), [`fw.kronecker(f2)`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.kronecker) | [`fv_concatenate_weights`](#t3toolbox.backend.algebra.fv_operations.fv_concatenate_weights), [`fv_kronecker_weights`](#t3toolbox.backend.algebra.fv_operations.fv_kronecker_weights) | [`ufv_concatenate_weights`](#t3toolbox.backend.algebra.ufv_operations.ufv_concatenate_weights), [`ufv_kronecker_weights`](#t3toolbox.backend.algebra.ufv_operations.ufv_kronecker_weights) |

In the backend, `0` in `fv_weighted_norm(u, fw, 0)` is the number of stack axes to keep. To
convert weights between ragged and uniform, see
[How do I convert between ragged and uniform representations?](ragged_uniform.md#weights)

## Tucker tensor trains

Complete program: [weights_t3.py](../../examples/howdoi/weights_t3.py)

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results
```

### What a weight does

A [`T3Weights`](#t3toolbox.tucker_tensor_train.T3Weights) holds one vector per Tucker edge (as long
as the Tucker rank) and one per TT edge, including the two boundary edges of length 1. Any vectors
of the right lengths will do:

```python
w = t3t.T3Weights(
    tucker_weights=tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks),
)
print(w.tucker_ranks, w.tt_ranks, w.is_consistent_with(x))
```

```text
(3, 5, 2) (1, 3, 2, 1) True
```

[`t3_absorb_weights`](#t3toolbox.tucker_tensor_train.t3_absorb_weights) multiplies the diagonals
into the cores. The result is an ordinary T3 at the same ranks, and its dense tensor is the network
with a diagonal on every internal edge:

```python
xw = t3t.t3_absorb_weights(x, w)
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

[`t3_weighted_norm`](#t3toolbox.tucker_tensor_train.t3_weighted_norm) and
[`t3_weighted_inner`](#t3toolbox.tucker_tensor_train.t3_weighted_inner) are the norm and inner
product of the absorbed T3s. Each T3 has its own weights, at its own ranks:

```python
wy = t3t.T3Weights(tuple(np.random.rand(n) + 0.5 for n in y.tucker_ranks),
                   tuple(np.random.rand(r) + 0.5 for r in y.tt_ranks))
YW = t3t.t3_absorb_weights(y, wy).to_dense()

print(np.isclose(t3t.t3_weighted_norm(x, w), np.linalg.norm(XW), atol=0))
print(np.isclose(t3t.t3_weighted_inner(x, w, y, wy), np.sum(XW * YW), atol=0))
```

```text
True
True
```

Weights that do not fit raise:

```python
try:
    t3t.t3_weighted_norm(y, w)
except ValueError as e:
    print('ValueError:', e)
```

```text
ValueError: t3_weighted_norm: weight widths do not match the train ranks: tucker (3, 5, 2) vs (2, 3, 2), tt (1, 3, 2, 1) vs (1, 2, 2, 1)
```

Weights act on cores, so a weighted norm depends on the representation, not only on the tensor.
Here `x2` represents the same tensor as `x`, with the Tucker basis of mode 0 in reverse order:

```python
(B0, B1, B2), (G0, G1, G2) = x.data
x2 = t3t.TuckerTensorTrain((B0[::-1], B1, B2), (G0[:, ::-1], G1, G2))
print(np.allclose(x2.to_dense(), X))
print(np.isclose(t3t.t3_weighted_norm(x2, w), t3t.t3_weighted_norm(x, w), atol=0))
```

```text
True
False
```

### Reciprocal and square root

[`reciprocal`](#t3toolbox.tucker_tensor_train.T3Weights.reciprocal) and
[`sqrt`](#t3toolbox.tucker_tensor_train.T3Weights.sqrt) act on every weight, entry by entry.
Absorbing the reciprocal undoes absorbing the weights, and absorbing the square root twice is
absorbing the weights once:

```python
print(np.allclose(t3t.t3_absorb_weights(xw, w.reciprocal()).to_dense(), X))

r = w.sqrt()
print(np.allclose(t3t.t3_absorb_weights(t3t.t3_absorb_weights(x, r), r).to_dense(), XW))
```

```text
True
True
```

### Weights for sums and products

The ranks of a sum add and those of an elementwise product multiply, and the weights follow.
[`concatenate`](#t3toolbox.tucker_tensor_train.T3Weights.concatenate) gives weights for `x + y`,
[`kronecker`](#t3toolbox.tucker_tensor_train.T3Weights.kronecker) for `x * y`. Absorbing them gives
the sum or product of the absorbed T3s:

```python
ws = w.concatenate(wy)
print(ws.tt_ranks, (x + y).tt_ranks)
print(np.allclose(t3t.t3_absorb_weights(x + y, ws).to_dense(), XW + YW))

wp = w.kronecker(wy)
print(wp.tt_ranks, (x * y).tt_ranks)
print(np.allclose(t3t.t3_absorb_weights(x * y, wp).to_dense(), XW * YW))
```

```text
(2, 5, 4, 2) (2, 5, 4, 2)
True
(1, 6, 4, 1) (1, 6, 4, 1)
True
```

## Tangent vectors

Complete program: [weights_tangent.py](../../examples/howdoi/weights_tangent.py)

A [`T3FrameWeights`](#t3toolbox.frame_variations_format.T3FrameWeights) has four families of `d`
vectors, one for each kind of leg of the variations: `up` on the Tucker variations, and `down`,
`left`, `right` on the three legs of the TT variations.
[`from_t3weights`](#t3toolbox.frame_variations_format.T3FrameWeights.from_t3weights) builds one from
T3 weights: `down` and `up` are the Tucker weights, `left` and `right` the TT weights without the
last and without the first edge. It fits tangent vectors at a point with minimal ranks, as here:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
w = t3t.T3Weights(tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
                  tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks))
fw = t3t.T3FrameWeights.from_t3weights(w)  # a metric on tangent coordinates at x
frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)              # two tangent vectors at x
v = t3t.MANIFOLD.randn(frame)

print(fw.down_ranks, fw.up_ranks, fw.left_ranks, fw.right_ranks)
print(fw.is_consistent_with(u))
```

```text
(3, 5, 2) (3, 5, 2) (1, 3, 2) (3, 2, 1)
True
```

### What the metric does

[`absorb_weights`](#t3toolbox.frame_variations_format.T3Tangent.absorb_weights) scales the coordinates and leaves
the frame alone. [`weighted_norm`](#t3toolbox.frame_variations_format.T3Tangent.weighted_norm) and
[`weighted_inner`](#t3toolbox.frame_variations_format.T3Tangent.weighted_inner) are the coordinate norm and inner
product of the scaled coordinates. On bare coordinates, the backend
[`fv_absorb_weights`](#t3toolbox.backend.algebra.fv_operations.fv_absorb_weights) does the same scaling:

```python
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_operations

uw, vw = u.absorb_weights(fw), v.absorb_weights(fw)
print(np.isclose(u.weighted_norm(fw), uw.coordinate_norm(), atol=0))
print(np.isclose(u.weighted_inner(v, fw), uw.coordinate_dot(vw), atol=0))
print(cw.corewise_equal(fv_operations.fv_absorb_weights(u.coordinates, fw.data), uw.coordinates))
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
print(np.isclose(u.weighted_norm(fw), np.sqrt(total), atol=0))
```

```text
True
```

With all weights equal to one, the weighted norm is the norm of the tangent vector:

```python
ones = t3t.T3FrameWeights(*(tuple(np.ones_like(a) for a in f) for f in fw.data))
print(np.isclose(u.weighted_norm(ones), np.linalg.norm(u.to_dense()), atol=0))
```

```text
True
```

The absorbed vector `uw` is a tangent vector at the same point, but it is no longer gauged, so its
coordinate norm is not the norm of its tensor (which
[`MANIFOLD.norm`](#t3toolbox.manifold.ManifoldGeometry.norm) gives).
[`gauged`](#t3toolbox.frame_variations_format.T3Tangent.gauged) gauges it again without changing the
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

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
ws = t3t.T3Weights(tuple(np.random.rand(2, n) + 0.5 for n in xs.tucker_ranks),
                   tuple(np.random.rand(2, r) + 0.5 for r in xs.tt_ranks))
print(ws.stack_shape, t3t.t3_weighted_norm(xs, ws).shape)

x1 = xs.unstack()[1]
print(np.isclose(t3t.t3_weighted_norm(xs, ws)[1], t3t.t3_weighted_norm(x1, ws.unstack()[1]), atol=0))
```

```text
(2,) (2,)
True
```

Unstacked weights apply to every element of the stack. `is_consistent_with` asks for the exact
stack, so it says `False` here although the operation runs:

```python
w1 = ws.unstack()[1]
print(t3t.t3_weighted_norm(xs, w1).shape, w1.is_consistent_with(xs))
print(np.isclose(t3t.t3_weighted_norm(xs, w1)[0], t3t.t3_weighted_norm(xs.unstack()[0], w1), atol=0))
```

```text
(2,) False
True
```

A metric on tangent vectors is one per base point. It has the frame stack `C`, not the stack
`K + C` of the variations, and it applies to all `K` vectors at its base point. Unlike `T3Weights`,
an unstacked metric does not broadcast over a stacked frame:

```python
frame = t3t.MANIFOLD.base_point(xs).frame                  # C = (2,)
fw = t3t.T3FrameWeights.from_t3weights(ws)
u = t3t.MANIFOLD.randn(frame, stack_shape=(3,))  # K = (3,)
print(frame.stack_shape, fw.stack_shape, u.stack_shape)
print(u.weighted_norm(fw).shape)

u1 = u.unstack_frame()[1]                        # the three vectors at base point 1
print(np.allclose(u.weighted_norm(fw)[:, 1], u1.weighted_norm(fw.unstack()[1])))

try:
    u.weighted_norm(fw.unstack()[1])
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
variations, so `is_consistent_with` cannot tell, but it does not fit the frame.
The tangent methods check the metric against the frame. The backend `fv_absorb_weights` on bare coordinates
has no frame to check against, and accepts it:

```python
from t3toolbox.backend.algebra import fv_operations

fw_kc = t3t.T3FrameWeights(*(tuple(np.stack([a, a, a]) for a in f) for f in fw.data))
print(fw_kc.is_consistent_with(u))
try:
    u.weighted_norm(fw_kc)
except ValueError as e:
    print('ValueError:', str(e).splitlines()[-1])
print(fv_operations.fv_absorb_weights(u.coordinates, fw_kc.data)[0][0].shape[:-2])
```

```text
True
ValueError: (3, 2) = weights.stack_shape != (2,) = frame.stack_shape
(3, 2)
```

[Batching and stacking](../batching_and_stacking.md) explains the two stacks.

## Uniform objects

Complete program: [weights_uniform.py](../../examples/howdoi/weights_uniform.py)

### Uniform Tucker tensor trains

[`UT3Weights`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights) pads the weights like the uniform
T3 they weight and carries the same masks.
[`UT3Weights.from_t3weights`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.from_t3weights)
converts ragged weights. The functions are the ragged ones with `ut3_` in front, and they agree with
them:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
w = t3t.T3Weights(tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
                  tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks))
wy = t3t.T3Weights(tuple(np.random.rand(n) + 0.5 for n in y.tucker_ranks),
                   tuple(np.random.rand(r) + 0.5 for r in y.tt_ranks))

ux, uy = t3t.UniformTuckerTensorTrain.from_t3(x), t3t.UniformTuckerTensorTrain.from_t3(y)
uw, uwy = t3t.UT3Weights.from_t3weights(w), t3t.UT3Weights.from_t3weights(wy)
print(uw, uw.is_consistent_with(ux))
print(np.allclose(t3t.ut3_absorb_weights(ux, uw).to_dense(), t3t.t3_absorb_weights(x, w).to_dense()))
print(np.isclose(t3t.ut3_weighted_norm(ux, uw), t3t.t3_weighted_norm(x, w), atol=0))
print(np.isclose(t3t.ut3_weighted_inner(ux, uw, uy, uwy), t3t.t3_weighted_inner(x, w, y, wy), atol=0))
```

```text
UT3Weights(d=3, n=5, r=3) True
True
True
True
```

The uniform `+` concatenates the ranks and the masks, the boundary ones included, so concatenated
weights fit `ux + uy`. `kronecker` exists, but there is no uniform elementwise product for its weights
to fit:

```python
print(uw.concatenate(uwy).tt_ranks.tolist(), (ux + uy).tt_ranks.tolist())
print(uw.concatenate(uwy).is_consistent_with(ux + uy))
```

```text
[2, 5, 4, 2] [2, 5, 4, 2]
True
```

### The padding

The weights must have the same padded sizes and masks as the T3. By default `from_t3weights` pads
tightly, so it does not fit a T3 padded above its ranks. Pass `n` and `r`:

```python
upad = t3t.UniformTuckerTensorTrain.from_t3(x, n=8, r=6)
print(upad, t3t.UT3Weights.from_t3weights(w))
try:
    t3t.ut3_weighted_norm(upad, t3t.UT3Weights.from_t3weights(w))
except ValueError:
    print('ut3_weighted_norm raises ValueError')

uwpad = t3t.UT3Weights.from_t3weights(w, n=upad.n, r=upad.r)
print(uwpad, uwpad.is_consistent_with(upad))
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=8, r=6) UT3Weights(d=3, n=5, r=3)
ut3_weighted_norm raises ValueError
UT3Weights(d=3, n=8, r=6) True
```

The padding holds zeros. Use [`reciprocal`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.reciprocal),
which keeps them zero, rather than dividing the supercores yourself, which turns them into `inf`:

```python
inv = uwpad.reciprocal()
print(np.isfinite(inv.tucker_weight_supercore).all())
with np.errstate(divide='ignore'):
    print(np.isinf(1.0 / uwpad.tucker_weight_supercore).any())
print(np.isclose(t3t.ut3_weighted_norm(upad, inv), t3t.t3_weighted_norm(x, w.reciprocal()), atol=0))
```

```text
True
True
True
```

### Uniform tangent vectors

[`UT3FrameWeights.from_ut3weights`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.from_ut3weights)
builds the metric, and the [`UT3Tangent`](#t3toolbox.uniform_manifold.UT3Tangent) methods are spelled
as in ragged:

```python
ufw = t3t.UT3FrameWeights.from_ut3weights(uw)
uu = t3t.UNIFORM_MANIFOLD.randn(t3t.UNIFORM_MANIFOLD.frame(ux))
print(ufw)
print(np.isclose(uu.weighted_norm(ufw), uu.absorb_weights(ufw).corewise_norm(), atol=0))

fw = t3t.T3FrameWeights.from_t3weights(w)  # the ragged twin
print(np.isclose(uu.weighted_norm(ufw), uu.to_t3tangent().weighted_norm(fw), atol=0))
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

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3_constructors.t3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
w = (tuple(np.random.rand(n) + 0.5 for n in (3, 5, 2)), tuple(np.random.rand(r) + 0.5 for r in (1, 3, 2, 1)))
wy = (tuple(np.random.rand(n) + 0.5 for n in (2, 3, 2)), tuple(np.random.rand(r) + 0.5 for r in (1, 2, 2, 1)))
XW = t3_to_dense(t3_operations.t3_absorb_weights(x, w))
YW = t3_to_dense(t3_operations.t3_absorb_weights(y, wy))

print(t3_operations.t3_weights_consistent(x, w), t3_operations.t3_weights_consistent(y, w))
print(np.isclose(t3_linalg.t3_weighted_norm(x, w), np.linalg.norm(XW), atol=0))
print(np.isclose(t3_linalg.t3_weighted_inner(x, w, y, wy), np.sum(XW * YW), atol=0))

inv = tuple(tuple(1 / a for a in f) for f in w)  # the reciprocal
print(np.allclose(t3_to_dense(t3_operations.t3_absorb_weights(t3_operations.t3_absorb_weights(x, w), inv)),
                  t3_to_dense(x)))

ws = t3_operations.t3_concatenate_weights(w, wy)
print(np.allclose(t3_to_dense(t3_operations.t3_absorb_weights(t3_linalg.t3_add(x, y), ws)), XW + YW))
wp = t3_operations.t3_kronecker_weights(w, wy)
print(np.allclose(t3_to_dense(t3_operations.t3_absorb_weights(t3_linalg.t3_mult(x, y), wp)), XW * YW))
```

```text
True False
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
fw = fv_operations.t3weights_to_t3frameweights(w)
shapes = fv_operations.fv_variation_shapes(frame)
u = tv_operations.tv_orthogonal_gauge_projection(frame, fv_operations.fv_variations_randn(shapes))
v = tv_operations.tv_orthogonal_gauge_projection(frame, fv_operations.fv_variations_randn(shapes))

uw, vw = fv_operations.fv_absorb_weights(u, fw), fv_operations.fv_absorb_weights(v, fw)
print(fv_operations.fv_weights_consistent(u, fw))
print(np.isclose(fv_operations.fv_weighted_norm(u, fw, 0), cw.corewise_norm(uw), atol=0))  # 0: no stack axes
print(np.isclose(fv_operations.fv_weighted_inner(u, v, fw, 0), cw.corewise_dot(uw, vw), atol=0))
```

```text
True
True
True
```

## Backend: uniform

Complete program: [weights_backend_uniform.py](../../examples/howdoi/weights_backend_uniform.py)

Uniform T3 weights are `(tucker_weights, tt_weights, masks)`: two supercores of shapes `(d, n)` and
`(d + 1, r)`, and the masks of the T3 they weight, which have the same shapes. Keep the padding
zero. The functions are in [`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations) and
[`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg). They do not check the masks, so call
`ut3_weights_consistent` first:

```python
import numpy as np
from t3toolbox.backend.algebra import ufv_conversions, ufv_operations, ut3_constructors, ut3_linalg, ut3_operations, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense

np.random.seed(0)
x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = ut3_constructors.ut3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

def random_weights(t):  # positive on the real slots, zero in the padding
    tucker_mask, tt_mask = t[3]
    return ((np.random.rand(*tucker_mask.shape) + 0.5) * tucker_mask,
            (np.random.rand(*tt_mask.shape) + 0.5) * tt_mask, t[3])

w, wy = random_weights(x), random_weights(y)
XW = ut3_to_dense(ut3_operations.ut3_absorb_weights(x, w))
YW = ut3_to_dense(ut3_operations.ut3_absorb_weights(y, wy))

print(w[0].shape, w[1].shape)
print(ut3_operations.ut3_weights_consistent(x, w), ut3_operations.ut3_weights_consistent(y, w))
print(np.isclose(ut3_linalg.ut3_weighted_norm(x, w), np.linalg.norm(XW), atol=0))
print(np.isclose(ut3_linalg.ut3_weighted_inner(x, w, y, wy), np.sum(XW * YW), atol=0))

inv = ut3_operations.ut3_reciprocal_weights(w)  # the padding stays zero
print(np.allclose(ut3_to_dense(ut3_operations.ut3_absorb_weights(ut3_operations.ut3_absorb_weights(x, w), inv)),
                  ut3_to_dense(x)))

xy = ut3_linalg.ut3_add(x, y)  # not squashed: boundary TT ranks 2
ws = ut3_operations.ut3_concatenate_weights(w, wy)
print(ut3_operations.ut3_weights_consistent(xy, ws))
print(np.allclose(ut3_to_dense(ut3_operations.ut3_absorb_weights(xy, ws)), XW + YW))

wp = ut3_operations.ut3_kronecker_weights(w, wy)  # ranks multiply; no uniform product to absorb into
print(wp[2][0].sum(axis=-1).tolist())             # the Tucker ranks, from the mask
```

```text
(3, 5) (4, 3)
True False
True
True
True
True
True
[6, 15, 4]
```

A uniform metric is `(down, up, left, right, masks)`. The functions are in
[`ufv_operations`](#t3toolbox.backend.algebra.ufv_operations), except the weighted norm and inner product,
which are in [`utv_operations`](#t3toolbox.backend.algebra.utv_operations). Fill the variations' supercores
with random numbers and gauge them, as on the
[tangent vectors page](tangent_vectors.md#backend-uniform-frames-and-variations):

```python
frame, v0 = ufv_conversions.ut3_orthogonal_representations(x)
fw = ufv_operations.ufv_weights_from_ut3_weights(w)

def randn_gauged():
    g = (np.random.randn(*v0[0].shape), np.random.randn(*v0[1].shape)) + v0[2:]
    return utv_operations.utv_orthogonal_gauge_projection(frame, g)

u, v = randn_gauged(), randn_gauged()
uw, vw = ufv_operations.ufv_absorb_weights(u, fw), ufv_operations.ufv_absorb_weights(v, fw)
print(ufv_operations.ufv_weights_consistent(u, fw))
print(np.isclose(utv_operations.ufv_weighted_norm(u, fw, 0), utv_operations.utv_corewise_inner(uw, uw, 0) ** 0.5, atol=0))
print(np.isclose(utv_operations.ufv_weighted_inner(u, v, fw, 0), utv_operations.utv_corewise_inner(uw, vw, 0), atol=0))
```

```text
True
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

[`T3Weights`](#t3toolbox.tucker_tensor_train.T3Weights):
[`tucker_weights`](#t3toolbox.tucker_tensor_train.T3Weights.tucker_weights),
[`tt_weights`](#t3toolbox.tucker_tensor_train.T3Weights.tt_weights),
[`tucker_ranks`](#t3toolbox.tucker_tensor_train.T3Weights.tucker_ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.T3Weights.tt_ranks),
[`stack_shape`](#t3toolbox.tucker_tensor_train.T3Weights.stack_shape),
[`is_consistent_with`](#t3toolbox.tucker_tensor_train.T3Weights.is_consistent_with),
[`reciprocal`](#t3toolbox.tucker_tensor_train.T3Weights.reciprocal),
[`sqrt`](#t3toolbox.tucker_tensor_train.T3Weights.sqrt),
[`concatenate`](#t3toolbox.tucker_tensor_train.T3Weights.concatenate),
[`kronecker`](#t3toolbox.tucker_tensor_train.T3Weights.kronecker),
[`unstack`](#t3toolbox.tucker_tensor_train.T3Weights.unstack).
Functions: [`t3_absorb_weights`](#t3toolbox.tucker_tensor_train.t3_absorb_weights),
[`t3_weighted_norm`](#t3toolbox.tucker_tensor_train.t3_weighted_norm),
[`t3_weighted_inner`](#t3toolbox.tucker_tensor_train.t3_weighted_inner)

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`tucker_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`unstack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.unstack),
[`+`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__add__),
[`*`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__mul__)

[`T3FrameWeights`](#t3toolbox.frame_variations_format.T3FrameWeights):
[`from_t3weights`](#t3toolbox.frame_variations_format.T3FrameWeights.from_t3weights),
[`data`](#t3toolbox.frame_variations_format.T3FrameWeights.data),
[`down_ranks`](#t3toolbox.frame_variations_format.T3FrameWeights.down_ranks),
[`up_ranks`](#t3toolbox.frame_variations_format.T3FrameWeights.up_ranks),
[`left_ranks`](#t3toolbox.frame_variations_format.T3FrameWeights.left_ranks),
[`right_ranks`](#t3toolbox.frame_variations_format.T3FrameWeights.right_ranks),
[`stack_shape`](#t3toolbox.frame_variations_format.T3FrameWeights.stack_shape),
[`is_consistent_with`](#t3toolbox.frame_variations_format.T3FrameWeights.is_consistent_with),
[`reciprocal`](#t3toolbox.frame_variations_format.T3FrameWeights.reciprocal),
[`sqrt`](#t3toolbox.frame_variations_format.T3FrameWeights.sqrt),
[`concatenate`](#t3toolbox.frame_variations_format.T3FrameWeights.concatenate),
[`kronecker`](#t3toolbox.frame_variations_format.T3FrameWeights.kronecker),
[`unstack`](#t3toolbox.frame_variations_format.T3FrameWeights.unstack).
Functions: [`fv_absorb_weights`](#t3toolbox.backend.algebra.fv_operations.fv_absorb_weights).

[`T3Tangent`](#t3toolbox.frame_variations_format.T3Tangent):
[`absorb_weights`](#t3toolbox.frame_variations_format.T3Tangent.absorb_weights),
[`weighted_norm`](#t3toolbox.frame_variations_format.T3Tangent.weighted_norm),
[`weighted_inner`](#t3toolbox.frame_variations_format.T3Tangent.weighted_inner),
[`coordinate_norm`](#t3toolbox.frame_variations_format.T3Tangent.coordinate_norm),
[`coordinate_dot`](#t3toolbox.frame_variations_format.T3Tangent.coordinate_dot),
[`is_gauged`](#t3toolbox.frame_variations_format.T3Tangent.is_gauged),
[`to_dense`](#t3toolbox.frame_variations_format.T3Tangent.to_dense),
[`coordinates`](#t3toolbox.frame_variations_format.T3Tangent.coordinates),
[`stack_shape`](#t3toolbox.frame_variations_format.T3Tangent.stack_shape),
[`unstack_frame`](#t3toolbox.frame_variations_format.T3Tangent.unstack_frame).
[`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`inner`](#t3toolbox.manifold.ManifoldGeometry.inner),
[`norm`](#t3toolbox.manifold.ManifoldGeometry.norm),
[`gauged`](#t3toolbox.frame_variations_format.T3Tangent.gauged)

Uniform. [`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain):
[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3).
[`UT3Weights`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights):
[`from_t3weights`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.from_t3weights),
[`is_consistent_with`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.is_consistent_with),
[`reciprocal`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.reciprocal),
[`sqrt`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.sqrt),
[`concatenate`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.concatenate),
[`kronecker`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.kronecker),
[`tt_ranks`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.tt_ranks),
[`tucker_weight_supercore`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.tucker_weight_supercore).
Functions: [`ut3_absorb_weights`](#t3toolbox.uniform_tucker_tensor_train.ut3_absorb_weights),
[`ut3_weighted_norm`](#t3toolbox.uniform_tucker_tensor_train.ut3_weighted_norm),
[`ut3_weighted_inner`](#t3toolbox.uniform_tucker_tensor_train.ut3_weighted_inner).
[`UT3FrameWeights`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights):
[`from_ut3weights`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.from_ut3weights),
[`is_consistent_with`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.is_consistent_with),
[`reciprocal`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.reciprocal),
[`sqrt`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.sqrt),
[`concatenate`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.concatenate),
[`kronecker`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.kronecker).
Functions: [`ufv_absorb_weights`](#t3toolbox.uniform_frame_variations_format.ufv_absorb_weights),
[`check_ufw_pair`](#t3toolbox.uniform_frame_variations_format.check_ufw_pair).
[`UT3Tangent`](#t3toolbox.uniform_manifold.UT3Tangent):
[`absorb_weights`](#t3toolbox.uniform_manifold.UT3Tangent.absorb_weights),
[`weighted_norm`](#t3toolbox.uniform_manifold.UT3Tangent.weighted_norm),
[`weighted_inner`](#t3toolbox.uniform_manifold.UT3Tangent.weighted_inner),
[`corewise_norm`](#t3toolbox.uniform_manifold.UT3Tangent.corewise_norm),
[`to_t3tangent`](#t3toolbox.uniform_manifold.UT3Tangent.to_t3tangent).
[`UNIFORM_MANIFOLD`](#t3toolbox.uniform_manifold.UNIFORM_MANIFOLD):
[`frame`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.frame),
[`randn`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.randn)

Backend, ragged. [`t3_operations`](#t3toolbox.backend.algebra.t3_operations):
[`t3_absorb_weights`](#t3toolbox.backend.algebra.t3_operations.t3_absorb_weights),
[`t3_weights_consistent`](#t3toolbox.backend.algebra.t3_operations.t3_weights_consistent),
[`t3_concatenate_weights`](#t3toolbox.backend.algebra.t3_operations.t3_concatenate_weights),
[`t3_kronecker_weights`](#t3toolbox.backend.algebra.t3_operations.t3_kronecker_weights).
[`t3_linalg`](#t3toolbox.backend.algebra.t3_linalg):
[`t3_weighted_norm`](#t3toolbox.backend.algebra.t3_linalg.t3_weighted_norm),
[`t3_weighted_inner`](#t3toolbox.backend.algebra.t3_linalg.t3_weighted_inner),
[`t3_add`](#t3toolbox.backend.algebra.t3_linalg.t3_add),
[`t3_mult`](#t3toolbox.backend.algebra.t3_linalg.t3_mult).
[`t3_constructors.t3_corewise_randn`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn).
[`fv_conversions.t3_orthogonal_representations`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations).
[`fv_operations`](#t3toolbox.backend.algebra.fv_operations):
[`t3weights_to_t3frameweights`](#t3toolbox.backend.algebra.fv_operations.t3weights_to_t3frameweights),
[`fv_absorb_weights`](#t3toolbox.backend.algebra.fv_operations.fv_absorb_weights),
[`fv_weights_consistent`](#t3toolbox.backend.algebra.fv_operations.fv_weights_consistent),
[`fv_weighted_norm`](#t3toolbox.backend.algebra.fv_operations.fv_weighted_norm),
[`fv_weighted_inner`](#t3toolbox.backend.algebra.fv_operations.fv_weighted_inner),
[`fv_concatenate_weights`](#t3toolbox.backend.algebra.fv_operations.fv_concatenate_weights),
[`fv_kronecker_weights`](#t3toolbox.backend.algebra.fv_operations.fv_kronecker_weights),
[`fv_variation_shapes`](#t3toolbox.backend.algebra.fv_operations.fv_variation_shapes),
[`fv_variations_randn`](#t3toolbox.backend.algebra.fv_operations.fv_variations_randn).
[`tv_operations.tv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_orthogonal_gauge_projection).
[`corewise`](#t3toolbox.backend.base.corewise):
[`corewise_norm`](#t3toolbox.backend.base.corewise.corewise_norm),
[`corewise_dot`](#t3toolbox.backend.base.corewise.corewise_dot)

Backend, uniform. [`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_absorb_weights`](#t3toolbox.backend.algebra.ut3_operations.ut3_absorb_weights),
[`ut3_weights_consistent`](#t3toolbox.backend.algebra.ut3_operations.ut3_weights_consistent),
[`ut3_reciprocal_weights`](#t3toolbox.backend.algebra.ut3_operations.ut3_reciprocal_weights),
[`ut3_sqrt_weights`](#t3toolbox.backend.algebra.ut3_operations.ut3_sqrt_weights),
[`ut3_concatenate_weights`](#t3toolbox.backend.algebra.ut3_operations.ut3_concatenate_weights),
[`ut3_kronecker_weights`](#t3toolbox.backend.algebra.ut3_operations.ut3_kronecker_weights).
[`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg):
[`ut3_weighted_norm`](#t3toolbox.backend.algebra.ut3_linalg.ut3_weighted_norm),
[`ut3_weighted_inner`](#t3toolbox.backend.algebra.ut3_linalg.ut3_weighted_inner),
[`ut3_add`](#t3toolbox.backend.algebra.ut3_linalg.ut3_add).
[`ut3_constructors.ut3_corewise_randn`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn).
[`ut3_conversions.t3weights_to_ut3weights`](#t3toolbox.backend.algebra.ut3_conversions.t3weights_to_ut3weights).
[`ufv_conversions.ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations).
[`ufv_operations`](#t3toolbox.backend.algebra.ufv_operations):
[`ufv_weights_from_ut3_weights`](#t3toolbox.backend.algebra.ufv_operations.ufv_weights_from_ut3_weights),
[`ufv_absorb_weights`](#t3toolbox.backend.algebra.ufv_operations.ufv_absorb_weights),
[`ufv_weights_consistent`](#t3toolbox.backend.algebra.ufv_operations.ufv_weights_consistent),
[`ufv_reciprocal_weights`](#t3toolbox.backend.algebra.ufv_operations.ufv_reciprocal_weights),
[`ufv_sqrt_weights`](#t3toolbox.backend.algebra.ufv_operations.ufv_sqrt_weights),
[`ufv_concatenate_weights`](#t3toolbox.backend.algebra.ufv_operations.ufv_concatenate_weights),
[`ufv_kronecker_weights`](#t3toolbox.backend.algebra.ufv_operations.ufv_kronecker_weights).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`ufv_weighted_norm`](#t3toolbox.backend.algebra.utv_operations.ufv_weighted_norm),
[`ufv_weighted_inner`](#t3toolbox.backend.algebra.utv_operations.ufv_weighted_inner),
[`utv_corewise_inner`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner),
[`utv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection)
