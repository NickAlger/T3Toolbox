# How do I convert between ragged and uniform representations?

[← All "How do I ...?" pages](index.md)

Every ragged object has a uniform twin, and each pair converts both ways:
`UniformTuckerTensorTrain.from_t3(x)` pads the cores of a T3 to one size and stacks them into two
supercores, and `ux.to_t3()` takes them apart again. Frames, coordinates, tangent vectors and weights
have the same pair of methods. Conversion never changes the tensor.

A ragged object (the default) is tuples of cores whose shapes differ from core to core. A uniform
object holds the same cores zero-padded to common sizes and stacked along a leading axis, plus
boolean **rank masks** that mark which slots are real. That layout suits `jit` and GPUs. Uniform
operations compute exactly what the ragged ones do on the real slots
([the uniform equivalence contract](../uniform_equivalence_contract.md)), so convert at the
boundary of your jitted code and convert back for what only the ragged layer has. Neither is always the faster one:
[which is faster](#which-is-faster).

**Frontend**: methods on the uniform classes.

| Object | Ragged → uniform | Uniform → ragged |
|---|---|---|
| T3, [stacked T3](#stacked-tucker-tensor-trains) | [`UniformTuckerTensorTrain.from_t3(x)`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3) | [`ux.to_t3()`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_t3) |
| [Tangent vector](#tangent-vectors) | [`UT3Tangent.from_t3tangent(u)`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.from_t3tangent) | [`uu.to_t3tangent()`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.to_t3tangent) |
| [Frame](#frames-and-base-points) | [`UT3Frame.from_t3frame(f)`](#t3toolbox.uniform_tangent_vectors.UT3Frame.from_t3frame) | [`uf.to_t3frame()`](#t3toolbox.uniform_tangent_vectors.UT3Frame.to_t3frame) |
| [Base point](#frames-and-base-points) | [`UT3BasePoint.from_t3basepoint(p)`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.from_t3basepoint) | [`up.to_t3basepoint()`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.to_t3basepoint) |
| [Weights](#weights) | [`UT3Weights.from_t3weights(w)`](#t3toolbox.experimental.weights.UT3Weights.from_t3weights) | [`uw.to_t3weights()`](#t3toolbox.experimental.weights.UT3Weights.to_t3weights) |
| [Frame weights](#weights) | [`UT3FrameWeights.from_t3frameweights(w)`](#t3toolbox.experimental.weights.UT3FrameWeights.from_t3frameweights) | [`uw.to_t3frameweights()`](#t3toolbox.experimental.weights.UT3FrameWeights.to_t3frameweights) |
| [Sample vectors](#sample-vectors-and-indices) | [`PackedVectors.pack(ww)`](#t3toolbox.uniform_tucker_tensor_train.PackedVectors.pack) | [`pw.unpack()`](#t3toolbox.uniform_tucker_tensor_train.PackedVectors.unpack) |

**Backend**: functions on the raw data (`.data`), run in
[Backend: Tucker tensor trains](#backend-tucker-tensor-trains) and
[Backend: tangent vectors and weights](#backend-tangent-vectors-and-weights).

| Raw data of a | Ragged → uniform | Uniform → ragged |
|---|---|---|
| T3, stacked T3 | [`t3_to_ut3(x)`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) | [`ut3_to_t3(ux, shape, masks)`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3) |
| tangent vector | frame and coordinates separately | frame and coordinates separately |
| frame | [`t3frame_to_ut3frame(f)`](#t3toolbox.backend.algebra.ufv_conversions.t3frame_to_ut3frame) | [`ut3frame_to_t3frame(uf)`](#t3toolbox.backend.algebra.ufv_conversions.ut3frame_to_t3frame) |
| coordinates | [`t3coordinates_to_ut3coordinates(v)`](#t3toolbox.backend.algebra.ufv_conversions.t3coordinates_to_ut3coordinates) | [`ut3coordinates_to_t3coordinates(uv, shape, masks)`](#t3toolbox.backend.algebra.ufv_conversions.ut3coordinates_to_t3coordinates) |
| weights | [`t3weights_to_ut3weights(w)`](#t3toolbox.experimental.weights_backend.t3weights_to_ut3weights) | [`ut3weights_to_t3weights(uw)`](#t3toolbox.experimental.weights_backend.ut3weights_to_t3weights) |
| frame weights | [`t3frameweights_to_ut3frameweights(w)`](#t3toolbox.experimental.weights_backend.t3frameweights_to_ut3frameweights) | [`ut3frameweights_to_t3frameweights(uw)`](#t3toolbox.experimental.weights_backend.ut3frameweights_to_t3frameweights) |
| [sample vectors](#sample-vectors-and-indices) | [`pack_vectors(ww)`](#t3toolbox.backend.sampling.packing.pack_vectors) | [`unpack_vectors(packed, mode_sizes)`](#t3toolbox.backend.sampling.packing.unpack_vectors) |
| [an entries index](#sample-vectors-and-indices) | [`pack_index(index)`](#t3toolbox.backend.sampling.packing.pack_index) | [`unpack_index(packed)`](#t3toolbox.backend.sampling.packing.unpack_index) |

Every `to_...` method returns one object for an unstacked input and a nested tuple of unstacked
objects for a stacked one ([why](#stacked-tucker-tensor-trains)). Every `from_...` method takes
optional padded sizes; the defaults pad to the largest real size.

## Tucker tensor trains

Complete program: [ragged_uniform_t3.py](../../examples/howdoi/ragged_uniform_t3.py)

[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3) and
[`to_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_t3) are exact
inverses. The round trip returns the same cores, bit for bit:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(ux)
print(np.allclose(ux.to_dense(), X))

y = ux.to_t3()
print(all(np.array_equal(a, b) for a, b in zip(x.data[0] + x.data[1], y.data[0] + y.data[1])))
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3)
True
True
```

The uniform T3 holds two supercores, [`tucker_supercore`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tucker_supercore) and
[`tt_supercore`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tt_supercore), with the core index first. The padded sizes are `N` for the
modes, `n` for the Tucker ranks and `r` for the TT ranks; the real mode sizes stay in `shape`:

```python
print(ux.tucker_supercore.shape)  # (d, n, N)
print(ux.tt_supercore.shape)      # (d, r, n, r)
print(ux.shape, ux.N, ux.n, ux.r)
```

```text
(3, 5, 12)
(3, 3, 5, 3)
(10, 11, 12) 12 5 3
```

The ranks are read off the [`masks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.masks), so on the uniform side they are integer arrays rather than tuples.
Each mask row marks the real slots of one edge:

```python
print(x.tucker_ranks, x.tt_ranks)    # ragged: tuples
print(ux.tucker_ranks, ux.tt_ranks)  # uniform: arrays, from the masks
print(ux.masks.tucker_edge_mask.astype(int))
```

```text
(3, 5, 2) (1, 3, 2, 1)
[3 5 2] [1 3 2 1]
[[1 1 1 0 0]
 [1 1 1 1 1]
 [1 1 0 0 0]]
```

### Choose the padded sizes

Pass `N`, `n` or `r` to pad wider than the default. The tensor and its ranks do not change; only
the padding grows:

```python
uz = t3t.UniformTuckerTensorTrain.from_t3(x, N=16, n=8, r=6)
print(uz)
print(uz.tucker_ranks, uz.tt_ranks)
print(np.allclose(uz.to_dense(), X))
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=16, n=8, r=6)
[3 5 2] [1 3 2 1]
True
```

You set them when two uniform objects must share a layout. Stacking uniform T3s needs equal `N`,
`n` and `r` ([below](#stacked-tucker-tensor-trains)); `direct_sum`, `inner` and `allclose` take any two paddings (the direct sum has the
padded ranks added, and the larger `N`). Room above the real ranks also lets an algorithm raise the ranks later without changing
array shapes, so the grown T3 still stacks with the old layout. A jitted function still recompiles:
the ranks are compiled in, not only the padded sizes ([what recompiles](numpy_jax.md#uniform-objects-under-jit)).

```python
print(ux.direct_sum(uz))
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=16, n=13, r=9)
```

[Uniform masks vs ranks](../uniform_masks_vs_ranks.md) explains how the masks behave under `direct_sum`.

### Boundary TT ranks

`from_t3` keeps the boundary TT ranks as they are, so the cores that come back are the ones that went
in. To bring the boundary ranks to 1 first, squash the ragged train
([Boundary legs](../boundary_legs.md)):

```python
w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 2, 3))  # boundary TT ranks 2 and 3
W = w.to_dense()

w1 = t3t.UniformTuckerTensorTrain.from_t3(w).to_t3()
w2 = t3t.UniformTuckerTensorTrain.from_t3(w.squash_tails()).to_t3()
print(w1.tt_ranks, np.allclose(w1.to_dense(), W))
print(w2.tt_ranks, np.allclose(w2.to_dense(), W))
```

```text
(2, 3, 2, 3) True
(1, 3, 2, 1) True
```

## Stacked Tucker tensor trains

Complete program: [ragged_uniform_stacked.py](../../examples/howdoi/ragged_uniform_stacked.py)

A stacked T3 converts the same way, and the stack axes go after the core index. The ranks become
one column per stack element. `to_t3` returns a tuple of unstacked T3s;
[`TuckerTensorTrain.stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack) puts them back
into one:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))

uxs = t3t.UniformTuckerTensorTrain.from_t3(xs)
print(uxs)
print(uxs.tucker_supercore.shape, uxs.tucker_ranks.shape)

tree = uxs.to_t3()
print(type(tree).__name__, len(tree), tree[0].stack_shape)
print(np.allclose(t3t.TuckerTensorTrain.stack(tree).to_dense(), xs.to_dense()))
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3, stack_shape=(4,))
(3, 4, 5, 12) (3, 4)
tuple 4 ()
True
```

The tuple is there because a uniform stack can hold T3s of **different ranks**, which no ragged
stacked T3 can ([more](stacking.md#ranks-may-vary-across-a-uniform-stack)). Build one with
[`UniformTuckerTensorTrain.stack`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.stack),
after padding every element to the same sizes:

```python
a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
b = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
ua = t3t.UniformTuckerTensorTrain.from_t3(a)
ub = t3t.UniformTuckerTensorTrain.from_t3(b, n=ua.n, r=ua.r)  # pad b like a

uab = t3t.UniformTuckerTensorTrain.stack((ua, ub))
print(uab)
print(uab.tucker_ranks)  # one column per element
print([t.tucker_ranks for t in uab.to_t3()])
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3, stack_shape=(2,))
[[3 2]
 [5 3]
 [2 2]]
[(3, 5, 2), (2, 3, 2)]
```

Padded differently, the two do not stack:

```python
try:
    t3t.UniformTuckerTensorTrain.stack((ua, t3t.UniformTuckerTensorTrain.from_t3(b)))
except ValueError:
    print('stacking different padded sizes raises ValueError')
```

```text
stacking different padded sizes raises ValueError
```

[Why uniform T3s let ranks vary across the stack](../uniform_ranks_and_varieties.md) gives the
reasons, and [Batching and stacking](../batching_and_stacking.md) the stack axes.

## Tangent vectors

Complete program: [ragged_uniform_tangent.py](../../examples/howdoi/ragged_uniform_tangent.py)

[`UT3Tangent.from_t3tangent`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.from_t3tangent) converts a
tangent vector, its frame and its coordinates together, and
[`to_t3tangent`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.to_t3tangent) converts back. The result is
the same vector, still at the same point, so it adds to the original:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame  # the tangent space at x
u = t3t.MANIFOLD.randn(frame)  # a tangent vector at x
U = u.to_dense()

uu = t3t.UT3Tangent.from_t3tangent(u)
print(uu.frame)
print(np.allclose(uu.to_dense(), U), uu.is_gauged())

back = uu.to_t3tangent()
print(np.allclose((back + u).to_dense(), 2 * U))
```

```text
UT3Frame(shape=(10, 11, 12), N=12, nD=5, nU=5, rL=3, rR=3)
True True
True
```

A frame has four rank stores (down, up, left, right), so it has five padded sizes: `N`, `nD`, `nU`,
`rL` and `rR`. `from_t3tangent` takes all five and pads the frame and the coordinates alike.
[Frames and coordinates](../frame_variations.md) describes the four stores.

The converted vector lives at the converted frame. A frame built from the uniform point instead
spans the same tangent space but in a different basis, so the two do not mix. Draw further uniform
vectors from [`uu.frame`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.frame):

```python
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
other = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(ux).frame)
try:
    uu + other
except ValueError:
    print('uu + other raises ValueError')

v = t3t.MANIFOLD.randn(uu.frame)
print(np.allclose((uu + v).to_dense(), U + v.to_dense()))
```

```text
uu + other raises ValueError
True
```

A stack of tangent vectors comes back as a tuple of unstacked ones;
[`T3Tangent.stack_tangents`](#t3toolbox.tangent_vectors.T3Tangent.stack_tangents) restacks them:

```python
us = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(3,))  # 3 tangent vectors at x
tree = t3t.UT3Tangent.from_t3tangent(us).to_t3tangent()
print(len(tree), np.allclose(t3t.T3Tangent.stack_tangents(tree).to_dense(), us.to_dense()))
```

```text
3 True
```

### Frames and base points

The frame and the base point also convert on their own, with
[`UT3Frame.from_t3frame`](#t3toolbox.uniform_tangent_vectors.UT3Frame.from_t3frame) and
[`UT3BasePoint.from_t3basepoint`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.from_t3basepoint).
The coordinates of a tangent vector are plain arrays, so they convert only with a frame, through
`from_t3tangent`:

```python
uf = t3t.UT3Frame.from_t3frame(frame)
up = t3t.UT3BasePoint.from_t3basepoint(t3t.MANIFOLD.base_point(x))
print(uf)
print(up)
print(np.allclose(up.to_ut3().to_dense(), x.to_dense()), up.is_consistent())
print(type(uf.to_t3frame()).__name__, type(up.to_t3basepoint()).__name__)
```

```text
UT3Frame(shape=(10, 11, 12), N=12, nD=5, nU=5, rL=3, rR=3)
UT3BasePoint(shape=(10, 11, 12), N=12, nD=5, nU=5, rL=3, rR=3)
True True
T3Frame T3BasePoint
```

## Weights

Complete program: [ragged_uniform_weights.py](../../examples/howdoi/ragged_uniform_weights.py)

[`UT3Weights.from_t3weights`](#t3toolbox.experimental.weights.UT3Weights.from_t3weights)
converts edge weights on a T3. Uniform weights must carry the same masks as the T3 they weight, so
pad them like it, with `n=ux.n, r=ux.r`:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.experimental.weights as t3w

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
weights = t3w.T3Weights(  # positive vectors as long as the ranks of x
    tucker_weights=tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks),
)

ux = t3t.UniformTuckerTensorTrain.from_t3(x, n=8, r=6)
uw = t3w.UT3Weights.from_t3weights(weights, n=ux.n, r=ux.r)
print(uw)
print(np.isclose(t3w.ut3_weighted_norm(ux, uw), t3w.t3_weighted_norm(x, weights)))
print(uw.to_t3weights().allclose(weights))
```

```text
UT3Weights(d=3, n=8, r=6)
True
True
```

With the default padding the weights fit only a T3 that is padded tightly too:

```python
try:
    t3w.ut3_weighted_norm(ux, t3w.UT3Weights.from_t3weights(weights))
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
```

```text
ValueError: ut3_weighted_norm: weights.tucker_weight_supercore and x.tucker_supercore disagree on the padded width n.
```

[`UT3FrameWeights.from_t3frameweights`](#t3toolbox.experimental.weights.UT3FrameWeights.from_t3frameweights)
converts a metric on tangent vectors. Pad it like the tangent's frame, with `nD`, `nU`, `rL`, `rR`
(the defaults match a tightly augmented frame, as here):

```python
frame_weights = t3w.T3FrameWeights.from_t3weights(weights)
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame)
uu = t3t.UT3Tangent.from_t3tangent(u)

ufw = t3w.UT3FrameWeights.from_t3frameweights(frame_weights)
print(ufw)
print(np.isclose(t3w.weighted_norm(uu, ufw), t3w.weighted_norm(u, frame_weights)))
print(ufw.to_t3frameweights().allclose(frame_weights))
```

```text
UT3FrameWeights(d=3, nD=5, nU=5, rL=3, rR=3)
True
True
```

[Edge weighting](../weighting.md) describes both kinds of weights, and
[How do I weight a Tucker tensor train or a tangent vector?](weights.md) shows them in use.

## Sample vectors and indices

Complete program: [ragged_uniform_sample.py](../../examples/howdoi/ragged_uniform_sample.py)

The sampling methods take and return per-mode objects, one array per mode: the vectors `ww` of `apply` and
`probe`, and what `probe` returns. On the uniform layer such an object is one array whose first axis is the
mode, padded to the width `N`, held in a
[`PackedVectors`](#t3toolbox.uniform_tucker_tensor_train.PackedVectors) with the mode sizes it was packed from:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
ww = [np.random.randn(7, N) for N in x.shape]  # 7 samples, one array per mode

pw = t3t.PackedVectors.pack(ww)
print(pw)
z = ux.probe(pw)  # a PackedVectors too
print([zi.shape for zi in z.unpack()])
print(all(np.allclose(a, b) for a, b in zip(z.unpack(), x.probe(ww))))
print(np.allclose(ux.apply(pw), x.apply(ww)))
```

```text
PackedVectors(mode_sizes=(10, 11, 12), N=12, array of shape (3, 7, 12), float64)
[(7, 10), (7, 11), (7, 12)]
True
True
```

On bare arrays, [`pack_vectors`](#t3toolbox.backend.sampling.packing.pack_vectors) and
[`unpack_vectors`](#t3toolbox.backend.sampling.packing.unpack_vectors) do the same. The mode sizes travel beside
the packed array, since a zero of the padding cannot be told apart from a zero of the data, and
[`form_of`](#t3toolbox.backend.sampling.packing.form_of) says which form an object is in. An entries index packs
to one integer array `(d,) + W` with [`pack_index`](#t3toolbox.backend.sampling.packing.pack_index), and
[`unpack_index`](#t3toolbox.backend.sampling.packing.unpack_index) gives the tuple back:

```python
from t3toolbox.backend.sampling.packing import form_of, pack_index, pack_vectors, unpack_index, unpack_vectors

packed = pack_vectors(ww)
print(packed.shape, form_of(ww), form_of(packed))
print([w.shape for w in unpack_vectors(packed, x.shape)])

index = (np.array([3, 0, 2]), np.array([1, 4, 4]), np.array([2, 5, 0]))  # 3 entries, numpy's multi-index
packed_index = pack_index(index)
print(packed_index.shape, np.allclose(ux.entries(packed_index), x.entries(index)))
print(all(np.array_equal(a, b) for a, b in zip(unpack_index(packed_index), index)))
```

```text
(3, 7, 12) ragged uniform
[(7, 10), (7, 11), (7, 12)]
(3, 3) True
True
```

A fitting batch checks its arrays against each other when it is made, and packs them all at once:
`ProbeBatch(...).pack()`
([Fitting](../fitting_and_optimization.md#46-the-weights-a-block-weight-and-a-full-weight)).

## Backend: Tucker tensor trains

Complete program: [ragged_uniform_backend_t3.py](../../examples/howdoi/ragged_uniform_backend_t3.py)

The frontend methods delegate to plain functions in
[`t3toolbox.backend.algebra.ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions). The ragged raw data is
`(tucker_cores, tt_cores)`; the uniform one is three values, the supercores
`(tucker_supercore, tt_supercore)`, the `shape`, and the masks `(tucker_edge_mask, tt_edge_mask)`.
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) takes the same `N`, `n` and `r` as
`from_t3`:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ut3_conversions, ut3_masking
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
X = t3_to_dense(x)

cores, shape, masks = ut3_conversions.t3_to_ut3(x)
(tucker_supercore, tt_supercore), (tucker_edge_mask, tt_edge_mask) = cores, masks
print(tucker_supercore.shape, tt_supercore.shape, shape)
print(tucker_edge_mask.shape, tt_edge_mask.shape, tucker_edge_mask.dtype)
masked = ut3_masking.ut3_apply_masks(cores, shape, masks)  # the supercores, zero in the padding
print(np.allclose(ut3_conversions.ut3_to_dense(masked, shape), X))

tucker_cores, tt_cores = ut3_conversions.ut3_to_t3(cores, shape, masks)
print([B.shape for B in tucker_cores], [G.shape for G in tt_cores])

(_, wide_tt_supercore), _, _ = ut3_conversions.t3_to_ut3(x, N=16, n=8, r=6)
print(wide_tt_supercore.shape)
```

```text
(3, 5, 12) (3, 3, 5, 3) (10, 11, 12)
(3, 5) (4, 3) bool
True
[(3, 10), (5, 11), (2, 12)] [(1, 3, 3), (3, 5, 2), (2, 2, 1)]
(3, 6, 8, 6)
```

A stacked T3 comes back as a tuple of unstacked core pairs:

```python
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,)).data
cores, shape, masks = ut3_conversions.t3_to_ut3(xs)
print(cores[0].shape, masks[0].shape)  # stack axes after the core index, in supercores and masks
pairs = ut3_conversions.ut3_to_t3(cores, shape, masks)
print(len(pairs), [G.shape for G in pairs[0][1]])
```

```text
(3, 4, 5, 12) (3, 4, 5)
4 [(1, 3, 3), (3, 5, 2), (2, 2, 1)]
```

## Backend: tangent vectors and weights

Complete program: [ragged_uniform_backend_tangent.py](../../examples/howdoi/ragged_uniform_backend_tangent.py)

Frames, coordinates and frame weights convert with the functions in
[`t3toolbox.backend.algebra.ufv_conversions`](#t3toolbox.backend.algebra.ufv_conversions). Convert the frame and the coordinates separately, and pad the
coordinates with the frame's sizes, or both at once with
[`t3tangent_to_ut3tangent`](#t3toolbox.backend.algebra.ufv_conversions.t3tangent_to_ut3tangent). The layouts are:

- frame: `(down, up, left, right)` cores ↔ `(down, up, left, right)` supercores
  of shapes `(d, nD, N)`, `(d, rL, nU, rR)`, `(d, rL, nD, rL)`, `(d, rR, nD, rR)`, the `shape`, and four masks;
- coordinates: `(tucker_coordinates, tt_coordinates)` ↔ `(tucker_coordinates, tt_coordinates)`, two supercores
  of shapes `(d, nU, N)`, `(d, rL, nD, rR)`, read through the frame's masks
  ([`ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks)), which the way back takes.

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import (tv_operations, ufv_conversions, ufv_masking, ut3_conversions, ut3_masking,
                                       utv_operations)
import t3toolbox.experimental.weights as t3w
import t3toolbox.experimental.weights_backend as t3w_backend

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
point = t3t.MANIFOLD.base_point(x).frame
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (tucker_coordinates, tt_coordinates)
U = tv_operations.tv_to_dense(frame, u)

uframe, shape, frame_masks = ufv_conversions.t3frame_to_ut3frame(frame)
N, nD = uframe[0].shape[-1], uframe[0].shape[-2]
rL, nU, rR = uframe[1].shape[-3:]
uu = ufv_conversions.t3coordinates_to_ut3coordinates(u, N=N, nD=nD, nU=nU, rL=rL, rR=rR)
print([s.shape for s in uframe])
print([s.shape for s in uu])
z, masks = utv_operations.utv_to_ut3(uframe, uu), utv_operations.utv_to_ut3_masks(frame_masks)  # a uniform T3
print(np.allclose(ut3_conversions.ut3_to_dense(ut3_masking.ut3_apply_masks(z, shape, masks), shape), U))

frame2 = ufv_conversions.ut3frame_to_t3frame(uframe, shape, frame_masks)
u2 = ufv_conversions.ut3coordinates_to_t3coordinates(uu, shape, ufv_masking.ufv_coordinate_masks(frame_masks))
print(np.allclose(tv_operations.tv_to_dense(frame2, u2), U))
```

```text
[(3, 5, 12), (3, 3, 5, 3), (3, 3, 5, 3), (3, 3, 5, 3)]
[(3, 5, 12), (3, 3, 5, 3)]
True
True
```

Weights have no `shape`. Uniform weights are `(tucker_weights, tt_weights, masks)` and uniform
frame weights `(down, up, left, right, masks)`, one padded vector per edge:

```python
weights = t3w.T3Weights(  # positive vectors as long as the ranks of x
    tucker_weights=tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks),
)
w = weights.data                                                  # (tucker_weights, tt_weights)
fw = t3w.T3FrameWeights.from_t3weights(weights).data              # (down, up, left, right)

(_, tt_supercore), _, _ = ut3_conversions.t3_to_ut3(x.data)
n, r = tt_supercore.shape[-2:]
uw = t3w_backend.t3weights_to_ut3weights(w, n=n, r=r)         # pad like the T3
ufw = t3w_backend.t3frameweights_to_ut3frameweights(fw, nD=nD, nU=nU, rL=rL, rR=rR)  # pad like the frame
print([s.shape for s in uw[:2]], [s.shape for s in ufw[:4]])

w2 = t3w_backend.ut3weights_to_t3weights(uw)
fw2 = t3w_backend.ut3frameweights_to_t3frameweights(ufw)
print(t3w.T3Weights(*w2).allclose(weights), t3w.T3FrameWeights(*fw2).allclose(t3w.T3FrameWeights(*fw)))
```

```text
[(3, 5), (4, 3)] [(3, 5), (3, 5), (3, 3), (3, 3)]
True True
```

## Which is faster

Compiled with jax on a GPU, the ragged form ran 1.3 to 3.6 times faster than the uniform one in every case we measured
(`d` from 4 to 32, TT ranks 32 and 128). The uniform form compiles faster on long chains, and can compile less often
while the ranks change.

| | Ragged | Uniform |
|---|---|---|
| Run time of a Gauss-Newton product, microseconds per sample: `d = 8` | 0.72 | 1.36 |
| `d = 16` | 1.79 | 2.72 |
| `d = 32` | 3.91 | 5.46 |
| Size of the compiled program | grows with `d` and the jet order | does not grow with `d` |
| Time to compile it | about the same at `d = 4`, 1.5 to 5 times longer at `d = 32` | |
| When the ranks change | every shape changes | shapes stay the same if you [pad to the largest ranks you will need](#choose-the-padded-sizes) |

(Measured on one NVIDIA A100 with jax 0.10.2 in float64, December 2026: applies with two derivatives, TT rank 32, Tucker
rank 16, 16,384 samples per call. Other machines and problems will differ.)

The uniform form does more arithmetic because it pads every site to the largest ranks, and the sites near the ends of a
chain have small ranks. With `d = 8`, TT rank 128 and Tucker rank 16, the TT ranks are
`(1, 16, 128, ..., 128, 16, 1)`: four of the eight sites are small, and are padded to 128. The ends matter less as `d` grows.

So for a long computation at fixed ranks, try ragged first. For many short ones at growing ranks, where compiling takes
most of the time, try uniform, padded once to the final ranks. New ranks still recompile a function you jit yourself
([uniform objects under jit](numpy_jax.md#uniform-objects-under-jit)), and padding costs run time: the work is that of
the padded ranks. If it matters, time both on your problem ([how to time a jax call](numpy_jax.md#timing)).

## See also

- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md): what the uniform layer computes without converting.
- [How do I work with stacked objects?](stacking.md#stacked-uniform-tucker-tensor-trains): uniform stacks, and ranks that vary across them.
- [How do I work with tangent vectors?](tangent_vectors.md#uniform-tangent-vectors): uniform tangent vectors.
- [How do I weight a Tucker tensor train or a tangent vector?](weights.md#uniform-objects): uniform weights.
- [How do I use NumPy or JAX arrays, and jit-compile my code?](numpy_jax.md#uniform-objects-under-jit): uniform objects under jit.
- [How do I run on a GPU?](gpu.md): precision and settings.
- [How do I control the memory and speed of a fit?](plans.md): chunks of samples, and the settings of a plan.
- [Entries, applies, and probes](../entries_apply_probe.md): the sampling methods and their per-mode arguments.
- [The uniform equivalence contract](../uniform_equivalence_contract.md): what the uniform layer
  promises.
- [Uniform masks vs ranks](../uniform_masks_vs_ranks.md): how the masks behave.
- [Why uniform T3s let ranks vary across the stack](../uniform_ranks_and_varieties.md).
- [Why the core index leads the supercore](../uniform_supercore_layout.md): the supercore layout.
- [Frames and coordinates](../frame_variations.md): the four rank stores of a frame.
- [Edge weighting](../weighting.md): weights on both layers.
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
[`stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack)

[`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain):
[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3),
[`to_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_t3),
[`to_dense`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_dense),
[`tucker_supercore`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tucker_supercore),
[`tt_supercore`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tt_supercore),
[`masks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.masks),
[`shape`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.shape),
[`N`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.N),
[`n`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.n),
[`r`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.r),
[`tucker_ranks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tt_ranks),
[`stack`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.stack),
[`direct_sum`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.direct_sum);
the masks: [`UT3Masks`](#t3toolbox.uniform_tucker_tensor_train.UT3Masks)

[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent):
[`coordinates`](#t3toolbox.tangent_vectors.T3Tangent.coordinates),
[`stack_tangents`](#t3toolbox.tangent_vectors.T3Tangent.stack_tangents),
[`weighted_norm`](#t3toolbox.experimental.weights.weighted_norm).
[`UT3Tangent`](#t3toolbox.uniform_tangent_vectors.UT3Tangent):
[`from_t3tangent`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.from_t3tangent),
[`to_t3tangent`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.to_t3tangent),
[`frame`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.frame),
[`is_gauged`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.is_gauged),
[`weighted_norm`](#t3toolbox.experimental.weights.weighted_norm)

[`UT3Frame`](#t3toolbox.uniform_tangent_vectors.UT3Frame):
[`from_t3frame`](#t3toolbox.uniform_tangent_vectors.UT3Frame.from_t3frame),
[`to_t3frame`](#t3toolbox.uniform_tangent_vectors.UT3Frame.to_t3frame).
[`UT3BasePoint`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint):
[`from_t3basepoint`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.from_t3basepoint),
[`to_t3basepoint`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.to_t3basepoint),
[`to_ut3`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.to_ut3),
[`is_consistent`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.is_consistent).
Geometries: [`MANIFOLD.base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn)

Weights. [`T3Weights`](#t3toolbox.experimental.weights.T3Weights):
[`allclose`](#t3toolbox.experimental.weights.T3Weights.allclose);
[`t3_weighted_norm`](#t3toolbox.experimental.weights.t3_weighted_norm).
[`UT3Weights`](#t3toolbox.experimental.weights.UT3Weights):
[`from_t3weights`](#t3toolbox.experimental.weights.UT3Weights.from_t3weights),
[`to_t3weights`](#t3toolbox.experimental.weights.UT3Weights.to_t3weights);
[`ut3_weighted_norm`](#t3toolbox.experimental.weights.ut3_weighted_norm).
[`T3FrameWeights`](#t3toolbox.experimental.weights.T3FrameWeights):
[`from_t3weights`](#t3toolbox.experimental.weights.T3FrameWeights.from_t3weights),
[`allclose`](#t3toolbox.experimental.weights.T3FrameWeights.allclose).
[`UT3FrameWeights`](#t3toolbox.experimental.weights.UT3FrameWeights):
[`from_t3frameweights`](#t3toolbox.experimental.weights.UT3FrameWeights.from_t3frameweights),
[`to_t3frameweights`](#t3toolbox.experimental.weights.UT3FrameWeights.to_t3frameweights)

Backend. [`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense),
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`t3weights_to_ut3weights`](#t3toolbox.experimental.weights_backend.t3weights_to_ut3weights),
[`ut3weights_to_t3weights`](#t3toolbox.experimental.weights_backend.ut3weights_to_t3weights).
[`ufv_conversions`](#t3toolbox.backend.algebra.ufv_conversions):
[`t3frame_to_ut3frame`](#t3toolbox.backend.algebra.ufv_conversions.t3frame_to_ut3frame),
[`ut3frame_to_t3frame`](#t3toolbox.backend.algebra.ufv_conversions.ut3frame_to_t3frame),
[`t3coordinates_to_ut3coordinates`](#t3toolbox.backend.algebra.ufv_conversions.t3coordinates_to_ut3coordinates),
[`ut3coordinates_to_t3coordinates`](#t3toolbox.backend.algebra.ufv_conversions.ut3coordinates_to_t3coordinates),
[`t3frameweights_to_ut3frameweights`](#t3toolbox.experimental.weights_backend.t3frameweights_to_ut3frameweights),
[`ut3frameweights_to_t3frameweights`](#t3toolbox.experimental.weights_backend.ut3frameweights_to_t3frameweights).
[`ufv_masking.ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks).
Sample vectors. [`PackedVectors`](#t3toolbox.uniform_tucker_tensor_train.PackedVectors):
[`pack`](#t3toolbox.uniform_tucker_tensor_train.PackedVectors.pack),
[`unpack`](#t3toolbox.uniform_tucker_tensor_train.PackedVectors.unpack).
[`packing`](#t3toolbox.backend.sampling.packing):
[`pack_vectors`](#t3toolbox.backend.sampling.packing.pack_vectors),
[`unpack_vectors`](#t3toolbox.backend.sampling.packing.unpack_vectors),
[`pack_index`](#t3toolbox.backend.sampling.packing.pack_index),
[`unpack_index`](#t3toolbox.backend.sampling.packing.unpack_index),
[`form_of`](#t3toolbox.backend.sampling.packing.form_of).
Sampling: [`probe`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe),
[`apply`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply),
[`entries`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries);
uniform: [`probe`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.probe),
[`apply`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.apply),
[`entries`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.entries)

Checks: [`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense),
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense),
[`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3)
