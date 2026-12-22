# How do I weight a Tucker tensor train or a tangent vector?

[← All "How do I ...?" pages](index.md)

An edge weight is a diagonal matrix placed on an internal edge of the network, stored as its
diagonal, one vector per edge. There are two kinds. A [`T3Weights`](#t3toolbox.tucker_tensor_train.T3Weights)
weights the edges of a Tucker tensor train (T3): absorbing it into the cores gives a new T3, and the
weighted norm is the norm of that T3. A [`T3FrameWeights`](#t3toolbox.frame_variations_format.T3FrameWeights)
is a diagonal metric on the coordinates (the variations) of a tangent vector. Both act on cores, so
the result depends on the representation, not only on the tensor. The usual weights are the
singular values from `t3svd`, which belong to the cores `t3svd` returns; their reciprocal is the
Grasedyck–Kramer weighting.

(These are not the `weight=` of the fitting layer, which scales residuals; see
[Edge weighting](../weighting.md).)

- **Frontend**: `x`, `y` are T3s, `u`, `v` tangent vectors, `w`, `fw` weights; all are objects.
  Ragged and uniform objects use different names here, so each has its own column.
- **Backend**: the same names are the raw arrays the objects hold (`.data`), and the operations are
  plain functions.

**Weights on a Tucker tensor train**

| To do | [Frontend, ragged](#tucker-tensor-trains) | [Frontend, uniform](#uniform-tucker-tensor-trains) | [Backend, ragged](#backend-ragged) | [Backend, uniform](#backend-uniform) |
|---|---|---|---|---|
| Weights from the singular values, for the `t3svd` result `xr` | [`xr, tsv, ttsv = x.t3svd()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd), then [`T3Weights(tsv, ttsv)`](#t3toolbox.tucker_tensor_train.T3Weights); if `x` came from `t3svd`, [`T3Weights.from_t3svd(x)`](#t3toolbox.tucker_tensor_train.T3Weights.from_t3svd) | [`xr, tsv, ttsv = x.t3svd()`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.t3svd), then [`UT3Weights(tsv, ttsv, xr.masks)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights); if `x` came from `t3svd`, [`UT3Weights.from_ut3svd(x)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.from_ut3svd) | [`t3svd(x)`](#t3toolbox.backend.t3_svd.t3svd), then `(tucker_sv, tt_sv)` | [`ut3svd(x)`](#t3toolbox.backend.ut3_svd.ut3svd), then `(tucker_sv, tt_sv, masks)` |
| Weights by hand | [`T3Weights(tucker, tt)`](#t3toolbox.tucker_tensor_train.T3Weights) | [`UT3Weights.from_t3weights(w, n, r)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.from_t3weights) | a pair of tuples of vectors | [`t3weights_to_ut3weights(w, n, r)`](#t3toolbox.backend.ut3_conversions.t3weights_to_ut3weights) |
| Check that they fit | [`w.is_consistent_with(x)`](#t3toolbox.tucker_tensor_train.T3Weights.is_consistent_with) | [`w.is_consistent_with(x)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.is_consistent_with) | [`t3_weights_consistent(x, w)`](#t3toolbox.backend.t3_operations.t3_weights_consistent) | [`ut3_weights_consistent(x, w)`](#t3toolbox.backend.ut3_operations.ut3_weights_consistent) |
| Absorb into the cores | [`t3_absorb_weights(x, w)`](#t3toolbox.tucker_tensor_train.t3_absorb_weights) | [`ut3_absorb_weights(x, w)`](#t3toolbox.uniform_tucker_tensor_train.ut3_absorb_weights) | [`t3_absorb_weights(x, w)`](#t3toolbox.backend.t3_operations.t3_absorb_weights) | [`ut3_absorb_weights(x, w)`](#t3toolbox.backend.ut3_operations.ut3_absorb_weights) |
| Weighted norm | [`t3_weighted_norm(x, w)`](#t3toolbox.tucker_tensor_train.t3_weighted_norm) | [`ut3_weighted_norm(x, w)`](#t3toolbox.uniform_tucker_tensor_train.ut3_weighted_norm) | [`t3_weighted_norm(x, w)`](#t3toolbox.backend.t3_linalg.t3_weighted_norm) | [`ut3_weighted_norm(x, w)`](#t3toolbox.backend.ut3_linalg.ut3_weighted_norm) |
| Weighted inner product | [`t3_weighted_inner(x, w, y, wy)`](#t3toolbox.tucker_tensor_train.t3_weighted_inner) | [`ut3_weighted_inner(x, w, y, wy)`](#t3toolbox.uniform_tucker_tensor_train.ut3_weighted_inner) | [`t3_weighted_inner(x, w, y, wy)`](#t3toolbox.backend.t3_linalg.t3_weighted_inner) | [`ut3_weighted_inner(x, w, y, wy)`](#t3toolbox.backend.ut3_linalg.ut3_weighted_inner) |
| Reciprocal, square root | [`w.reciprocal()`](#t3toolbox.tucker_tensor_train.T3Weights.reciprocal), [`w.sqrt()`](#t3toolbox.tucker_tensor_train.T3Weights.sqrt) | [`w.reciprocal()`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.reciprocal), [`w.sqrt()`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.sqrt) | `tuple(tuple(1 / a for a in f) for f in w)`, `tuple(tuple(np.sqrt(a) for a in f) for f in w)` | [`ut3_reciprocal_weights(w)`](#t3toolbox.backend.ut3_operations.ut3_reciprocal_weights), [`ut3_sqrt_weights(w)`](#t3toolbox.backend.ut3_operations.ut3_sqrt_weights) |
| Weights of a sum `x + y` | [`w.concatenate(wy)`](#t3toolbox.tucker_tensor_train.T3Weights.concatenate) | [`w.concatenate(wy)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.concatenate), [fits `ut3_add`, not `+`](#uniform-tucker-tensor-trains) | [`t3_concatenate_weights(w, wy)`](#t3toolbox.backend.t3_operations.t3_concatenate_weights) | [`ut3_concatenate_weights(w, wy)`](#t3toolbox.backend.ut3_operations.ut3_concatenate_weights) |
| Weights of a product `x * y` | [`w.kronecker(wy)`](#t3toolbox.tucker_tensor_train.T3Weights.kronecker) | [`w.kronecker(wy)`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.kronecker) (no uniform product to absorb into) | [`t3_kronecker_weights(w, wy)`](#t3toolbox.backend.t3_operations.t3_kronecker_weights) | [`ut3_kronecker_weights(w, wy)`](#t3toolbox.backend.ut3_operations.ut3_kronecker_weights) (no uniform product to absorb into) |

**Metrics on tangent vectors**

| To do | [Frontend, ragged](#tangent-vectors) | [Frontend, uniform](#uniform-tangent-vectors) | [Backend, ragged](#backend-ragged) | [Backend, uniform](#backend-uniform) |
|---|---|---|---|---|
| Frame and singular values | [`t3svd_orthogonal_representations(x)`](#t3toolbox.frame_variations_format.t3svd_orthogonal_representations) | [`ut3svd_orthogonal_representations(x)`](#t3toolbox.uniform_frame_variations_format.ut3svd_orthogonal_representations) | [`t3svd`](#t3toolbox.backend.t3_svd.t3svd), then [`t3_orthogonal_representations(.., already_left_orthogonal=True)`](#t3toolbox.backend.fv_conversions.t3_orthogonal_representations) | [`ut3svd`](#t3toolbox.backend.ut3_svd.ut3svd), then [`ut3_orthogonal_representations(.., already_left_orthogonal=True)`](#t3toolbox.backend.ufv_conversions.ut3_orthogonal_representations) |
| Metric from T3 weights | [`T3FrameWeights.from_t3weights(w)`](#t3toolbox.frame_variations_format.T3FrameWeights.from_t3weights) | [`UT3FrameWeights.from_ut3weights(w)`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.from_ut3weights) | [`t3weights_to_t3frameweights(w)`](#t3toolbox.backend.fv_operations.t3weights_to_t3frameweights) | [`ufv_weights_from_ut3_weights(w)`](#t3toolbox.backend.ufv_operations.ufv_weights_from_ut3_weights) |
| Check that it fits | [`fw.is_consistent_with(u)`](#t3toolbox.frame_variations_format.T3FrameWeights.is_consistent_with); against the frame, [`check_fw_pair(frame, fw)`](#t3toolbox.frame_variations_format.check_fw_pair) (raises) | [`fw.is_consistent_with(u)`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.is_consistent_with); against the frame, [`check_ufw_pair(frame, fw)`](#t3toolbox.uniform_frame_variations_format.check_ufw_pair) (raises) | [`fv_weights_consistent(u, fw)`](#t3toolbox.backend.fv_operations.fv_weights_consistent) | [`ufv_weights_consistent(u, fw)`](#t3toolbox.backend.ufv_operations.ufv_weights_consistent) |
| Absorb into the variations | [`u.absorb_weights(fw)`](#t3toolbox.manifold.T3Tangent.absorb_weights); on bare variations, [`fv_absorb_weights(u.variations, fw)`](#t3toolbox.frame_variations_format.fv_absorb_weights) | [`u.absorb_weights(fw)`](#t3toolbox.uniform_manifold.UT3Tangent.absorb_weights); on bare variations, [`ufv_absorb_weights(u.variations, fw)`](#t3toolbox.uniform_frame_variations_format.ufv_absorb_weights) | [`fv_absorb_weights(u, fw)`](#t3toolbox.backend.fv_operations.fv_absorb_weights) | [`ufv_absorb_weights(u, fw)`](#t3toolbox.backend.ufv_operations.ufv_absorb_weights) |
| Weighted norm | [`u.weighted_norm(fw)`](#t3toolbox.manifold.T3Tangent.weighted_norm) | [`u.weighted_norm(fw)`](#t3toolbox.uniform_manifold.UT3Tangent.weighted_norm) | [`fv_weighted_norm(u, fw, 0)`](#t3toolbox.backend.fv_operations.fv_weighted_norm) | [`ufv_weighted_norm(u, fw, 0)`](#t3toolbox.backend.utv_operations.ufv_weighted_norm) |
| Weighted inner product | [`u.weighted_inner(v, fw)`](#t3toolbox.manifold.T3Tangent.weighted_inner) | [`u.weighted_inner(v, fw)`](#t3toolbox.uniform_manifold.UT3Tangent.weighted_inner) | [`fv_weighted_inner(u, v, fw, 0)`](#t3toolbox.backend.fv_operations.fv_weighted_inner) | [`ufv_weighted_inner(u, v, fw, 0)`](#t3toolbox.backend.utv_operations.ufv_weighted_inner) |
| Reciprocal, square root | [`fw.reciprocal()`](#t3toolbox.frame_variations_format.T3FrameWeights.reciprocal), [`fw.sqrt()`](#t3toolbox.frame_variations_format.T3FrameWeights.sqrt) | [`fw.reciprocal()`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.reciprocal), [`fw.sqrt()`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.sqrt) | `tuple(tuple(1 / a for a in f) for f in fw)`, `tuple(tuple(np.sqrt(a) for a in f) for f in fw)` | [`ufv_reciprocal_weights(fw)`](#t3toolbox.backend.ufv_operations.ufv_reciprocal_weights), [`ufv_sqrt_weights(fw)`](#t3toolbox.backend.ufv_operations.ufv_sqrt_weights) |
| Concatenate, Kronecker | [`fw.concatenate(f2)`](#t3toolbox.frame_variations_format.T3FrameWeights.concatenate), [`fw.kronecker(f2)`](#t3toolbox.frame_variations_format.T3FrameWeights.kronecker) | [`fw.concatenate(f2)`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.concatenate), [`fw.kronecker(f2)`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.kronecker) | [`fv_concatenate_weights`](#t3toolbox.backend.fv_operations.fv_concatenate_weights), [`fv_kronecker_weights`](#t3toolbox.backend.fv_operations.fv_kronecker_weights) | [`ufv_concatenate_weights`](#t3toolbox.backend.ufv_operations.ufv_concatenate_weights), [`ufv_kronecker_weights`](#t3toolbox.backend.ufv_operations.ufv_kronecker_weights) |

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
as the Tucker rank) and one per TT edge, including the two boundary edges of length 1:

```python
w = t3t.T3Weights(
    tucker_weights=tuple(np.random.rand(n) for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) for r in x.tt_ranks),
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
wy = t3t.T3Weights(tuple(np.random.rand(n) for n in y.tucker_ranks),
                   tuple(np.random.rand(r) for r in y.tt_ranks))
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

### Singular values as weights

Weights act on cores, so a weighted norm depends on the representation, not only on the tensor.
Here are two representations of the tensor `X`, one with the Tucker basis of mode 0 in reverse
order, and they give different weighted norms:

```python
(B0, B1, B2), (G0, G1, G2) = x.data
x2 = t3t.TuckerTensorTrain((B0[::-1], B1, B2), (G0[:, ::-1], G1, G2))  # Tucker basis 0 reversed
print(np.allclose(x2.to_dense(), X))
print(np.isclose(t3t.t3_weighted_norm(x2, w), t3t.t3_weighted_norm(x, w), atol=0))
```

```text
True
False
```

The singular values of [`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) belong to
the cores it returns, so take both from the same call. On those cores the weighted norm depends only
on the tensor, for the singular values and their powers, provided no zero singular value is kept
(the reciprocal needs this, as shown below): rounding `x` and rounding
`x2` give the same number. Absorbing the singular values into the unrounded `x` gives another
number, with no error:

```python
xr, tucker_sv, tt_sv = x.t3svd()  # xr: the same tensor, in the t3svd gauge
s = t3t.T3Weights(tucker_sv, tt_sv)

x2r, tucker_sv2, tt_sv2 = x2.t3svd()
s2 = t3t.T3Weights(tucker_sv2, tt_sv2)
print(np.isclose(t3t.t3_weighted_norm(xr, s), t3t.t3_weighted_norm(x2r, s2), atol=0))
print(np.isclose(t3t.t3_weighted_norm(xr, s), t3t.t3_weighted_norm(x, s), atol=0))  # wrong cores
```

```text
True
False
```

[`T3Weights.from_t3svd(x)`](#t3toolbox.tucker_tensor_train.T3Weights.from_t3svd) runs `t3svd` and
keeps only the singular values. Use it when `x` already came from `t3svd`:

```python
print(t3t.T3Weights.from_t3svd(xr).allclose(s))
```

```text
True
```

Without truncation (the default), the Tucker weights are the singular values of the mode-`i`
matricizations, TT weight `i` holds those of the unfolding that separates modes `0, ..., i-1` from
the rest, and the two boundary weights hold the norm (see the [glossary](../glossary.md)):

```python
X1 = np.moveaxis(X, 1, 0).reshape(11, -1)  # mode-1 matricization
print(np.allclose(s.tucker_weights[1], np.linalg.svd(X1, compute_uv=False)[:5]))
print(np.allclose(s.tt_weights[1], np.linalg.svd(X.reshape(10, -1), compute_uv=False)[:3]))
print(np.isclose(s.tt_weights[0][0], x.norm()), np.isclose(s.tt_weights[3][0], x.norm()))
```

```text
True
True
True True
```

[`reciprocal`](#t3toolbox.tucker_tensor_train.T3Weights.reciprocal) gives the inverse-singular-value
(Grasedyck–Kramer) weights, and [`sqrt`](#t3toolbox.tucker_tensor_train.T3Weights.sqrt) the square
roots. Absorbing the reciprocal undoes absorbing the weights, and absorbing the square root twice is
absorbing the weights once:

```python
gk = s.reciprocal()
print(np.allclose(t3t.t3_absorb_weights(t3t.t3_absorb_weights(xr, s), gk).to_dense(), X))

r = s.sqrt()
twice = t3t.t3_absorb_weights(t3t.t3_absorb_weights(xr, r), r)
print(np.allclose(twice.to_dense(), t3t.t3_absorb_weights(xr, s).to_dense()))
```

```text
True
True
```

A lossless `t3svd` keeps redundant rank, with singular values that are zero (from a zero-padded
input) or round-off small (from `x + x`, which is `2 * x` though its cores do not say so). Their
reciprocals are infinite or huge, and the weighted norm then raises or means nothing. When the ranks
may be redundant, round with a tolerance before taking the reciprocal (see
[choosing ranks from the singular values](rounding.md#choose-ranks-from-the-singular-values)):

```python
z = x + x
zr, tucker_sv, tt_sv = z.t3svd()
print(zr.tucker_ranks, np.max(t3t.T3Weights(tucker_sv, tt_sv).reciprocal().tucker_weights[0]) > 1e10)

zr, tucker_sv, tt_sv = z.t3svd(rtol=1e-10)
print(zr.tucker_ranks, np.max(t3t.T3Weights(tucker_sv, tt_sv).reciprocal().tucker_weights[0]) < 1)
```

```text
(6, 10, 4) True
(3, 5, 2) True
```

For T3s with shared Tucker factors, `from_t3svd(x, sharing=...)` gives weights equal within each
group, and [`has_shared_tucker_weights`](#t3toolbox.tucker_tensor_train.T3Weights.has_shared_tucker_weights)
checks that; see [Shared Tucker factors](../sharing.md).

### Weights for sums and products

The ranks of a sum add and those of an elementwise product multiply, and the weights follow.
[`concatenate`](#t3toolbox.tucker_tensor_train.T3Weights.concatenate) gives weights for `x + y`,
[`kronecker`](#t3toolbox.tucker_tensor_train.T3Weights.kronecker) for `x * y`. Absorbing them gives
the sum or product of the absorbed T3s. This holds for any weights; for singular values, the result
is not the singular values of the sum or the product.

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
last and without the first edge.

The singular values belong to the frame that `t3svd` produces.
[`t3svd_orthogonal_representations`](#t3toolbox.frame_variations_format.t3svd_orthogonal_representations)
returns that frame together with the singular values:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame, _, s = t3t.t3svd_orthogonal_representations(x)  # the frame at x, and x's singular values
gk = t3t.T3FrameWeights.from_t3weights(s).reciprocal()  # the Grasedyck-Kramer metric
u = t3t.MANIFOLD.randn(frame)                           # two tangent vectors at x
v = t3t.MANIFOLD.randn(frame)

print(gk.down_ranks, gk.up_ranks, gk.left_ranks, gk.right_ranks)
print(gk.is_consistent_with(u))
```

```text
(3, 5, 2) (3, 5, 2) (1, 3, 2) (3, 2, 1)
True
```

### What the metric does

[`absorb_weights`](#t3toolbox.manifold.T3Tangent.absorb_weights) scales the variations and leaves
the frame alone. [`weighted_norm`](#t3toolbox.manifold.T3Tangent.weighted_norm) and
[`weighted_inner`](#t3toolbox.manifold.T3Tangent.weighted_inner) are the coordinate norm and inner
product of the scaled variations. On bare variations,
[`fv_absorb_weights`](#t3toolbox.frame_variations_format.fv_absorb_weights) does the same scaling:

```python
uw, vw = u.absorb_weights(gk), v.absorb_weights(gk)
print(np.isclose(u.weighted_norm(gk), uw.corewise_norm()))
print(np.isclose(u.weighted_inner(v, gk), uw.corewise_inner(vw)))
print(t3t.fv_absorb_weights(u.variations, gk).corewise_equal(uw.variations))
```

```text
True
True
True
```

Written out, each coordinate is multiplied by the weights on its legs:

```python
total = 0.0
for V, H, dn, up, lf, rt in zip(*u.variations.data, *gk.data):
    total += np.sum((up[:, None] * V) ** 2)
    total += np.sum((lf[:, None, None] * dn[None, :, None] * rt[None, None, :] * H) ** 2)
print(np.isclose(u.weighted_norm(gk), np.sqrt(total)))
```

```text
True
```

With all weights equal to one, the weighted norm is the norm of the tangent vector:

```python
ones = t3t.T3FrameWeights(*(tuple(np.ones_like(a) for a in f) for f in gk.data))
print(np.isclose(u.weighted_norm(ones), np.linalg.norm(u.to_dense())))
```

```text
True
```

The absorbed vector `uw` is a tangent vector at the same point, but it is no longer gauged, so
[`MANIFOLD.inner`](#t3toolbox.manifold.ManifoldGeometry.inner) and
[`MANIFOLD.norm`](#t3toolbox.manifold.ManifoldGeometry.norm) raise on it.
[`MANIFOLD.project_oblique`](#t3toolbox.manifold.ManifoldGeometry.project_oblique) gauges it again
without changing the vector:

```python
print(uw.is_gauged(), t3t.MANIFOLD.project_oblique(uw).is_gauged())
```

```text
False True
```

### Use the frame the singular values belong to

The singular values weight the coordinates of the `t3svd` frame. The default frame,
[`MANIFOLD.frame(x)`](#t3toolbox.manifold.ManifoldGeometry.frame), has the same ranks but other
coordinates. The metric fits it, nothing raises, and the same vector gets a different weighted
norm. Here the metric is the singular values themselves:

```python
sw = t3t.T3FrameWeights.from_t3weights(s)
other_frame = t3t.MANIFOLD.frame(x)
u2 = t3t.MANIFOLD.project_ambient(other_frame, u.to_dense())  # u in that frame's coordinates
print(np.allclose(u2.to_dense(), u.to_dense()))
print(np.isclose(u2.weighted_norm(sw), u.weighted_norm(sw)))
```

```text
True
False
```

With the reciprocal `gk` the gap can be much smaller, but it is not zero in general.

## Stacked weights

Complete program: [weights_stacked.py](../../examples/howdoi/weights_stacked.py)

Weights on a stacked T3 have the same stack, and give one number per element. `t3svd` rounds
each element and returns stacked singular values:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
xs, tucker_sv, tt_sv = xs.t3svd()  # the same tensors, in the t3svd gauge
ws = t3t.T3Weights(tucker_sv, tt_sv)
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
frame, _, s = t3t.t3svd_orthogonal_representations(xs)  # C = (2,)
gk = t3t.T3FrameWeights.from_t3weights(s).reciprocal()
u = t3t.MANIFOLD.randn(frame, stack_shape=(3,))          # K = (3,)
print(frame.stack_shape, gk.stack_shape, u.stack_shape)
print(u.weighted_norm(gk).shape)

u1 = u.unstack_frame()[1]                                # the three vectors at base point 1
print(np.allclose(u.weighted_norm(gk)[:, 1], u1.weighted_norm(gk.unstack()[1])))

try:
    u.weighted_norm(gk.unstack()[1])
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
[`check_fw_pair`](#t3toolbox.frame_variations_format.check_fw_pair) checks the metric against the
frame, and the tangent methods run that check. `fv_absorb_weights` on bare variations has no frame
to check against, and accepts it:

```python
from t3toolbox.frame_variations_format import check_fw_pair

gk_kc = t3t.T3FrameWeights(*(tuple(np.stack([a, a, a]) for a in f) for f in gk.data))
print(gk_kc.is_consistent_with(u))
try:
    check_fw_pair(frame, gk_kc)  # u.weighted_norm(gk_kc) raises the same error
except ValueError as e:
    print('ValueError:', str(e).splitlines()[-1])
print(t3t.fv_absorb_weights(u.variations, gk_kc).stack_shape)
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
T3 they weight and carries the same masks. As in ragged, take the singular values and the cores
from one `t3svd` call. The functions are the ragged ones with `ut3_` in front, and they agree with
them:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
xr, tucker_sv, tt_sv = x.t3svd()  # ragged, for comparison
s = t3t.T3Weights(tucker_sv, tt_sv)
yr, tucker_sv, tt_sv = y.t3svd()
sy = t3t.T3Weights(tucker_sv, tt_sv)

ux, tucker_sv, tt_sv = t3t.UniformTuckerTensorTrain.from_t3(x).t3svd()
uw = t3t.UT3Weights(tucker_sv, tt_sv, ux.masks)
uy, tucker_sv, tt_sv = t3t.UniformTuckerTensorTrain.from_t3(y).t3svd()
uwy = t3t.UT3Weights(tucker_sv, tt_sv, uy.masks)
print(uw, uw.is_consistent_with(ux))
print(t3t.UT3Weights.from_ut3svd(ux).allclose(uw))  # the shortcut, for a ux from t3svd
print(np.allclose(t3t.ut3_absorb_weights(ux, uw).to_dense(), t3t.t3_absorb_weights(xr, s).to_dense()))
print(np.isclose(t3t.ut3_weighted_norm(ux, uw.reciprocal()), t3t.t3_weighted_norm(xr, s.reciprocal()), atol=0))
print(np.isclose(t3t.ut3_weighted_inner(ux, uw, uy, uwy), t3t.t3_weighted_inner(xr, s, yr, sy), atol=0))
```

```text
UT3Weights(d=3, n=5, r=3) True
True
True
True
True
```

The uniform `+` resets the boundary TT ranks to 1, so concatenated weights do not fit `ux + uy`.
They fit the unsquashed sum of the [backend](#backend-uniform). `kronecker` exists, but there is no
uniform elementwise product for its weights to fit:

```python
print(uw.concatenate(uwy).tt_ranks.tolist(), (ux + uy).tt_ranks.tolist())
print(uw.concatenate(uwy).is_consistent_with(ux + uy))
```

```text
[2, 5, 4, 2] [1, 5, 4, 1]
False
```

### The padding

The weights must have the same padded sizes and masks as the T3. By default `from_ut3svd` pads
tightly, so it does not fit a T3 padded above its ranks. Pass `n` and `r`. Here `upad` is the
rounded `xr`, padded above, so it is still in the `t3svd` gauge:

```python
upad = t3t.UniformTuckerTensorTrain.from_t3(xr, n=8, r=6)
print(upad, t3t.UT3Weights.from_ut3svd(upad))
try:
    t3t.ut3_weighted_norm(upad, t3t.UT3Weights.from_ut3svd(upad))
except ValueError:
    print('ut3_weighted_norm raises ValueError')

uwpad = t3t.UT3Weights.from_ut3svd(upad, n=upad.n, r=upad.r)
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
gk = uwpad.reciprocal()
print(np.isfinite(gk.tucker_weight_supercore).all())
with np.errstate(divide='ignore'):
    print(np.isinf(1.0 / uwpad.tucker_weight_supercore).any())
print(np.isclose(t3t.ut3_weighted_norm(upad, gk), t3t.t3_weighted_norm(xr, s.reciprocal()), atol=0))
```

```text
True
True
True
```

### Uniform tangent vectors

[`ut3svd_orthogonal_representations`](#t3toolbox.uniform_frame_variations_format.ut3svd_orthogonal_representations)
and [`UT3FrameWeights.from_ut3weights`](#t3toolbox.uniform_frame_variations_format.UT3FrameWeights.from_ut3weights)
build the metric, and the [`UT3Tangent`](#t3toolbox.uniform_manifold.UT3Tangent) methods are spelled
as in ragged:

```python
uframe, _, us = t3t.ut3svd_orthogonal_representations(ux)
ugk = t3t.UT3FrameWeights.from_ut3weights(us).reciprocal()
uu = t3t.UNIFORM_MANIFOLD.randn(uframe)
print(ugk)
print(np.isclose(uu.weighted_norm(ugk), uu.absorb_weights(ugk).corewise_norm(), atol=0))

frame, _, s = t3t.t3svd_orthogonal_representations(x)  # the ragged twin
gk = t3t.T3FrameWeights.from_t3weights(s).reciprocal()
print(np.isclose(uu.weighted_norm(ugk), uu.to_t3tangent().weighted_norm(gk), atol=0))
```

```text
UT3FrameWeights(d=3, nD=5, nU=5, rL=3, rR=3)
True
True
```

## Backend: ragged

Complete program: [weights_backend.py](../../examples/howdoi/weights_backend.py)

T3 weights are `(tucker_weights, tt_weights)`, two tuples of vectors. They are exactly what
[`t3svd`](#t3toolbox.backend.t3_svd.t3svd) returns after the T3. The functions are in
[`t3_operations`](#t3toolbox.backend.t3_operations) and [`t3_linalg`](#t3toolbox.backend.t3_linalg):

```python
import numpy as np
import t3toolbox.corewise as cw
from t3toolbox.backend import (fv_conversions, fv_operations, t3_constructors, t3_linalg,
                               t3_operations, t3_svd, tv_operations)
from t3toolbox.backend.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3_constructors.t3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
x, tucker_sv, tt_sv = t3_svd.t3svd(x)  # x keeps its tensor and ranks, in the t3svd gauge
y, tucker_sv_y, tt_sv_y = t3_svd.t3svd(y)
w, wy = (tucker_sv, tt_sv), (tucker_sv_y, tt_sv_y)
XW = t3_to_dense(t3_operations.t3_absorb_weights(x, w))
YW = t3_to_dense(t3_operations.t3_absorb_weights(y, wy))

print(t3_operations.t3_weights_consistent(x, w), t3_operations.t3_weights_consistent(y, w))
print(np.isclose(t3_linalg.t3_weighted_norm(x, w), np.linalg.norm(XW)))
print(np.isclose(t3_linalg.t3_weighted_inner(x, w, y, wy), np.sum(XW * YW)))

gk = tuple(tuple(1 / a for a in f) for f in w)  # the reciprocal
print(np.allclose(t3_to_dense(t3_operations.t3_absorb_weights(t3_operations.t3_absorb_weights(x, w), gk)),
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

A metric is `(down, up, left, right)`, four tuples of vectors. Build the frame in the `t3svd` gauge
with `already_left_orthogonal=True`, which is what the frontend's
`t3svd_orthogonal_representations` does. The functions are in
[`fv_operations`](#t3toolbox.backend.fv_operations). They do not check that the metric belongs to
the frame:

```python
frame, _ = fv_conversions.t3_orthogonal_representations(x, already_left_orthogonal=True)
fw = fv_operations.t3weights_to_t3frameweights(gk)  # the Grasedyck-Kramer metric
shapes = fv_operations.fv_variation_shapes(frame)
u = tv_operations.tv_orthogonal_gauge_projection(frame, fv_operations.fv_variations_randn(shapes))
v = tv_operations.tv_orthogonal_gauge_projection(frame, fv_operations.fv_variations_randn(shapes))

uw, vw = fv_operations.fv_absorb_weights(u, fw), fv_operations.fv_absorb_weights(v, fw)
print(fv_operations.fv_weights_consistent(u, fw))
print(np.isclose(fv_operations.fv_weighted_norm(u, fw, 0), cw.corewise_norm(uw)))  # 0: no stack axes
print(np.isclose(fv_operations.fv_weighted_inner(u, v, fw, 0), cw.corewise_dot(uw, vw)))
```

```text
True
True
True
```

## Backend: uniform

Complete program: [weights_backend_uniform.py](../../examples/howdoi/weights_backend_uniform.py)

Uniform T3 weights are `(tucker_weights, tt_weights, masks)`, two padded supercores and the masks
of the T3 they weight. [`ut3svd`](#t3toolbox.backend.ut3_svd.ut3svd) returns the two supercores; the
masks are those of the T3 it returns. The functions are in
[`ut3_operations`](#t3toolbox.backend.ut3_operations) and
[`ut3_linalg`](#t3toolbox.backend.ut3_linalg). They do not check the masks, so call
`ut3_weights_consistent` first:

```python
import numpy as np
from t3toolbox.backend import (ufv_conversions, ufv_operations, ut3_constructors, ut3_linalg,
                               ut3_operations, ut3_svd, utv_operations)
from t3toolbox.backend.ut3_conversions import ut3_to_dense

np.random.seed(0)
x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = ut3_constructors.ut3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
x, tucker_sv, tt_sv = ut3_svd.ut3svd(x)
y, tucker_sv_y, tt_sv_y = ut3_svd.ut3svd(y)
w, wy = (tucker_sv, tt_sv, x[3]), (tucker_sv_y, tt_sv_y, y[3])
XW = ut3_to_dense(ut3_operations.ut3_absorb_weights(x, w))
YW = ut3_to_dense(ut3_operations.ut3_absorb_weights(y, wy))

print(ut3_operations.ut3_weights_consistent(x, w), ut3_operations.ut3_weights_consistent(y, w))
print(np.isclose(ut3_linalg.ut3_weighted_norm(x, w), np.linalg.norm(XW)))
print(np.isclose(ut3_linalg.ut3_weighted_inner(x, w, y, wy), np.sum(XW * YW)))

gk = ut3_operations.ut3_reciprocal_weights(w)  # the padding stays zero
print(np.allclose(ut3_to_dense(ut3_operations.ut3_absorb_weights(ut3_operations.ut3_absorb_weights(x, w), gk)),
                  ut3_to_dense(x)))

xy = ut3_linalg.ut3_add(x, y)  # not squashed: boundary TT ranks 2
ws = ut3_operations.ut3_concatenate_weights(w, wy)
print(ut3_operations.ut3_weights_consistent(xy, ws))
print(np.allclose(ut3_to_dense(ut3_operations.ut3_absorb_weights(xy, ws)), XW + YW))

wp = ut3_operations.ut3_kronecker_weights(w, wy)  # ranks multiply; no uniform product to absorb into
print(wp[2][0].sum(axis=-1).tolist())             # the Tucker ranks, from the mask
```

```text
True False
True
True
True
True
True
[6, 15, 4]
```

A uniform metric is `(down, up, left, right, masks)`. The functions are in
[`ufv_operations`](#t3toolbox.backend.ufv_operations), except the weighted norm and inner product,
which are in [`utv_operations`](#t3toolbox.backend.utv_operations). Fill the variations' supercores
with random numbers and gauge them, as on the
[tangent vectors page](tangent_vectors.md#backend-uniform-frames-and-variations):

```python
frame, v0 = ufv_conversions.ut3_orthogonal_representations(x, already_left_orthogonal=True)
fw = ufv_operations.ufv_weights_from_ut3_weights(gk)  # the Grasedyck-Kramer metric

def randn_gauged():
    g = (np.random.randn(*v0[0].shape), np.random.randn(*v0[1].shape)) + v0[2:]
    return utv_operations.utv_orthogonal_gauge_projection(frame, g)

u, v = randn_gauged(), randn_gauged()
uw, vw = ufv_operations.ufv_absorb_weights(u, fw), ufv_operations.ufv_absorb_weights(v, fw)
print(ufv_operations.ufv_weights_consistent(u, fw))
print(np.isclose(utv_operations.ufv_weighted_norm(u, fw, 0), utv_operations.utv_corewise_inner(uw, uw, 0) ** 0.5))
print(np.isclose(utv_operations.ufv_weighted_inner(u, v, fw, 0), utv_operations.utv_corewise_inner(uw, vw, 0)))
```

```text
True
True
True
```

## See also

- [Edge weighting](../weighting.md): the design of both kinds of weights.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md#weights)
- [How do I work with tangent vectors?](tangent_vectors.md): frames, the gauge, `project_oblique`.
- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md): the sums and products whose
  weights `concatenate` and `kronecker` give.
- [How do I round a Tucker tensor train?](rounding.md): `t3svd` and its singular values.
- [How do I work with stacked objects?](stacking.md)
- [Batching and stacking](../batching_and_stacking.md): the frame stack `C` and the tangent stack `K`.
- [Shared Tucker factors](../sharing.md): weights for T3s with tied factors.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`T3Weights`](#t3toolbox.tucker_tensor_train.T3Weights):
[`from_t3svd`](#t3toolbox.tucker_tensor_train.T3Weights.from_t3svd),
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
[`unstack`](#t3toolbox.tucker_tensor_train.T3Weights.unstack),
[`has_shared_tucker_weights`](#t3toolbox.tucker_tensor_train.T3Weights.has_shared_tucker_weights).
Functions: [`t3_absorb_weights`](#t3toolbox.tucker_tensor_train.t3_absorb_weights),
[`t3_weighted_norm`](#t3toolbox.tucker_tensor_train.t3_weighted_norm),
[`t3_weighted_inner`](#t3toolbox.tucker_tensor_train.t3_weighted_inner)

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`tucker_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`norm`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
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
Frames: [`t3svd_orthogonal_representations`](#t3toolbox.frame_variations_format.t3svd_orthogonal_representations).
Functions: [`fv_absorb_weights`](#t3toolbox.frame_variations_format.fv_absorb_weights),
[`check_fw_pair`](#t3toolbox.frame_variations_format.check_fw_pair)

[`T3Tangent`](#t3toolbox.manifold.T3Tangent):
[`absorb_weights`](#t3toolbox.manifold.T3Tangent.absorb_weights),
[`weighted_norm`](#t3toolbox.manifold.T3Tangent.weighted_norm),
[`weighted_inner`](#t3toolbox.manifold.T3Tangent.weighted_inner),
[`corewise_norm`](#t3toolbox.manifold.T3Tangent.corewise_norm),
[`corewise_inner`](#t3toolbox.manifold.T3Tangent.corewise_inner),
[`is_gauged`](#t3toolbox.manifold.T3Tangent.is_gauged),
[`to_dense`](#t3toolbox.manifold.T3Tangent.to_dense),
[`variations`](#t3toolbox.manifold.T3Tangent.variations),
[`stack_shape`](#t3toolbox.manifold.T3Tangent.stack_shape),
[`unstack_frame`](#t3toolbox.manifold.T3Tangent.unstack_frame).
[`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`frame`](#t3toolbox.manifold.ManifoldGeometry.frame),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`inner`](#t3toolbox.manifold.ManifoldGeometry.inner),
[`norm`](#t3toolbox.manifold.ManifoldGeometry.norm),
[`project_oblique`](#t3toolbox.manifold.ManifoldGeometry.project_oblique),
[`project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient)

Uniform. [`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain):
[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3).
[`UT3Weights`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights):
[`from_ut3svd`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.from_ut3svd),
[`from_t3weights`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.from_t3weights),
[`is_consistent_with`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.is_consistent_with),
[`reciprocal`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.reciprocal),
[`sqrt`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.sqrt),
[`concatenate`](#t3toolbox.uniform_tucker_tensor_train.UT3Weights.concatenate),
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
Frames: [`ut3svd_orthogonal_representations`](#t3toolbox.uniform_frame_variations_format.ut3svd_orthogonal_representations).
Functions: [`ufv_absorb_weights`](#t3toolbox.uniform_frame_variations_format.ufv_absorb_weights),
[`check_ufw_pair`](#t3toolbox.uniform_frame_variations_format.check_ufw_pair).
[`UT3Tangent`](#t3toolbox.uniform_manifold.UT3Tangent):
[`absorb_weights`](#t3toolbox.uniform_manifold.UT3Tangent.absorb_weights),
[`weighted_norm`](#t3toolbox.uniform_manifold.UT3Tangent.weighted_norm),
[`weighted_inner`](#t3toolbox.uniform_manifold.UT3Tangent.weighted_inner),
[`corewise_norm`](#t3toolbox.uniform_manifold.UT3Tangent.corewise_norm),
[`corewise_inner`](#t3toolbox.uniform_manifold.UT3Tangent.corewise_inner),
[`to_t3tangent`](#t3toolbox.uniform_manifold.UT3Tangent.to_t3tangent).
[`UNIFORM_MANIFOLD`](#t3toolbox.uniform_manifold.UNIFORM_MANIFOLD):
[`randn`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.randn)

Backend, ragged. [`t3_operations`](#t3toolbox.backend.t3_operations):
[`t3_absorb_weights`](#t3toolbox.backend.t3_operations.t3_absorb_weights),
[`t3_weights_consistent`](#t3toolbox.backend.t3_operations.t3_weights_consistent),
[`t3_concatenate_weights`](#t3toolbox.backend.t3_operations.t3_concatenate_weights),
[`t3_kronecker_weights`](#t3toolbox.backend.t3_operations.t3_kronecker_weights).
[`t3_linalg`](#t3toolbox.backend.t3_linalg):
[`t3_weighted_norm`](#t3toolbox.backend.t3_linalg.t3_weighted_norm),
[`t3_weighted_inner`](#t3toolbox.backend.t3_linalg.t3_weighted_inner),
[`t3_add`](#t3toolbox.backend.t3_linalg.t3_add),
[`t3_mult`](#t3toolbox.backend.t3_linalg.t3_mult).
[`t3_svd.t3svd`](#t3toolbox.backend.t3_svd.t3svd).
[`fv_conversions.t3_orthogonal_representations`](#t3toolbox.backend.fv_conversions.t3_orthogonal_representations).
[`fv_operations`](#t3toolbox.backend.fv_operations):
[`t3weights_to_t3frameweights`](#t3toolbox.backend.fv_operations.t3weights_to_t3frameweights),
[`fv_absorb_weights`](#t3toolbox.backend.fv_operations.fv_absorb_weights),
[`fv_weights_consistent`](#t3toolbox.backend.fv_operations.fv_weights_consistent),
[`fv_weighted_norm`](#t3toolbox.backend.fv_operations.fv_weighted_norm),
[`fv_weighted_inner`](#t3toolbox.backend.fv_operations.fv_weighted_inner),
[`fv_concatenate_weights`](#t3toolbox.backend.fv_operations.fv_concatenate_weights),
[`fv_kronecker_weights`](#t3toolbox.backend.fv_operations.fv_kronecker_weights),
[`fv_variation_shapes`](#t3toolbox.backend.fv_operations.fv_variation_shapes),
[`fv_variations_randn`](#t3toolbox.backend.fv_operations.fv_variations_randn).
[`tv_operations.tv_orthogonal_gauge_projection`](#t3toolbox.backend.tv_operations.tv_orthogonal_gauge_projection).
[`corewise`](#t3toolbox.corewise):
[`corewise_norm`](#t3toolbox.corewise.corewise_norm),
[`corewise_dot`](#t3toolbox.corewise.corewise_dot)

Backend, uniform. [`ut3_operations`](#t3toolbox.backend.ut3_operations):
[`ut3_absorb_weights`](#t3toolbox.backend.ut3_operations.ut3_absorb_weights),
[`ut3_weights_consistent`](#t3toolbox.backend.ut3_operations.ut3_weights_consistent),
[`ut3_reciprocal_weights`](#t3toolbox.backend.ut3_operations.ut3_reciprocal_weights),
[`ut3_sqrt_weights`](#t3toolbox.backend.ut3_operations.ut3_sqrt_weights),
[`ut3_concatenate_weights`](#t3toolbox.backend.ut3_operations.ut3_concatenate_weights),
[`ut3_kronecker_weights`](#t3toolbox.backend.ut3_operations.ut3_kronecker_weights).
[`ut3_linalg`](#t3toolbox.backend.ut3_linalg):
[`ut3_weighted_norm`](#t3toolbox.backend.ut3_linalg.ut3_weighted_norm),
[`ut3_weighted_inner`](#t3toolbox.backend.ut3_linalg.ut3_weighted_inner),
[`ut3_add`](#t3toolbox.backend.ut3_linalg.ut3_add).
[`ut3_svd.ut3svd`](#t3toolbox.backend.ut3_svd.ut3svd).
[`ut3_conversions.t3weights_to_ut3weights`](#t3toolbox.backend.ut3_conversions.t3weights_to_ut3weights).
[`ufv_conversions.ut3_orthogonal_representations`](#t3toolbox.backend.ufv_conversions.ut3_orthogonal_representations).
[`ufv_operations`](#t3toolbox.backend.ufv_operations):
[`ufv_weights_from_ut3_weights`](#t3toolbox.backend.ufv_operations.ufv_weights_from_ut3_weights),
[`ufv_absorb_weights`](#t3toolbox.backend.ufv_operations.ufv_absorb_weights),
[`ufv_weights_consistent`](#t3toolbox.backend.ufv_operations.ufv_weights_consistent),
[`ufv_reciprocal_weights`](#t3toolbox.backend.ufv_operations.ufv_reciprocal_weights),
[`ufv_sqrt_weights`](#t3toolbox.backend.ufv_operations.ufv_sqrt_weights),
[`ufv_concatenate_weights`](#t3toolbox.backend.ufv_operations.ufv_concatenate_weights),
[`ufv_kronecker_weights`](#t3toolbox.backend.ufv_operations.ufv_kronecker_weights).
[`utv_operations`](#t3toolbox.backend.utv_operations):
[`ufv_weighted_norm`](#t3toolbox.backend.utv_operations.ufv_weighted_norm),
[`ufv_weighted_inner`](#t3toolbox.backend.utv_operations.ufv_weighted_inner),
[`utv_corewise_inner`](#t3toolbox.backend.utv_operations.utv_corewise_inner),
[`utv_orthogonal_gauge_projection`](#t3toolbox.backend.utv_operations.utv_orthogonal_gauge_projection)
