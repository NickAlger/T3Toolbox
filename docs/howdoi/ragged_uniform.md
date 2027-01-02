# How do I convert between ragged and uniform representations?

[← All "How do I ...?" pages](index.md)

[`ut3.from_t3(x)`](#t3toolbox.uniform.tucker_tensor_train.from_t3) makes a uniform T3 of a ragged one, and [`ut3.to_t3(ux, masks)`](#t3toolbox.uniform.tucker_tensor_train.to_t3) goes back, where `ut3` is
`t3toolbox.uniform`. Frames, points, tangent vectors and the others have the same pair of functions. Conversion never changes the tensor.

A **ragged** object (the default) is tuples of cores whose shapes differ from core to core. A **uniform** object holds the same cores padded to common sizes and
stacked along a leading axis, in two or more arrays, the *supercores*. That layout suits `jit` and GPUs: the sizes of the arrays say nothing about the ranks, so one compiled
program serves them all. Which slots of the padding are in use is said by another object, the **masks**, and you keep both:

```text
    ragged x                               uniform ux                         masks
    Tucker cores (3,10), (5,11), (2,12)    one array (3, 5, 12)               * * * . .    mode 0: rank 3
                                           (mode, Tucker slot, mode index)    * * * * *    mode 1: rank 5
                                                                              * * . . .    mode 2: rank 2
```

A `*` is a **real slot**, and holds a row of a core; a `.` is padding. [The real slots](#the-real-slots) shows what the common operations do to them.
Convert at the boundary of your jitted code, and convert back for what only the ragged layer has. Neither is always the faster one:
[which is faster](#which-is-faster).

**Functions of `t3toolbox.uniform`.** Each `from_...` returns the arrays and the masks; each `to_...` takes both. What stands at a frame goes with the masks of the frame.

| Object | Ragged → uniform | Uniform → ragged |
|---|---|---|
| T3, [stacked T3](#stacked-tucker-tensor-trains) | [`ut3.from_t3(x)`](#t3toolbox.uniform.tucker_tensor_train.from_t3) | [`ut3.to_t3(ux, masks)`](#t3toolbox.uniform.tucker_tensor_train.to_t3) |
| [Tangent vector](#tangent-vectors) | [`ut3.from_t3tangent(u)`](#t3toolbox.uniform.tangent_vectors.from_t3tangent) | [`ut3.to_t3tangent(uu, masks)`](#t3toolbox.uniform.tangent_vectors.to_t3tangent) |
| [Covector](#frames-and-base-points) | [`ut3.from_t3cotangent(g)`](#t3toolbox.uniform.tangent_vectors.from_t3cotangent) | [`ut3.to_t3cotangent(ug, masks)`](#t3toolbox.uniform.tangent_vectors.to_t3cotangent) |
| [Frame](#frames-and-base-points) | [`ut3.from_t3frame(f)`](#t3toolbox.uniform.tangent_vectors.from_t3frame) | [`ut3.to_t3frame(uf, masks)`](#t3toolbox.uniform.tangent_vectors.to_t3frame) |
| [Base point](#frames-and-base-points) | [`ut3.from_t3basepoint(p)`](#t3toolbox.uniform.tangent_vectors.from_t3basepoint) | [`ut3.to_t3basepoint(up, masks)`](#t3toolbox.uniform.tangent_vectors.to_t3basepoint) |
| [Vector of the core space](#frames-and-base-points) | [`ut3.from_t3corewisetangent(v, ux, masks)`](#t3toolbox.uniform.corewise_vectors.from_t3corewisetangent) | [`ut3.to_t3corewisetangent(uv, masks)`](#t3toolbox.uniform.corewise_vectors.to_t3corewisetangent) |
| [Weights](#weights) | [`UT3Weights.from_t3weights(w)`](#t3toolbox.experimental.weights.UT3Weights.from_t3weights) | [`uw.to_t3weights()`](#t3toolbox.experimental.weights.UT3Weights.to_t3weights) |
| [Frame weights](#weights) | [`UT3FrameWeights.from_t3frameweights(w)`](#t3toolbox.experimental.weights.UT3FrameWeights.from_t3frameweights) | [`uw.to_t3frameweights()`](#t3toolbox.experimental.weights.UT3FrameWeights.to_t3frameweights) |
| [Sample vectors](#sample-vectors-and-indices) | [`PackedVectors.pack(ww)`](#t3toolbox.uniform.packed_vectors.PackedVectors.pack) | [`pw.unpack()`](#t3toolbox.uniform.packed_vectors.PackedVectors.unpack) |

**Backend**: functions on the raw data, run in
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

Every `to_...` function returns one object for an unstacked input and a nested tuple of unstacked
objects for a stacked one ([why](#stacked-tucker-tensor-trains)). Every `from_...` function takes
optional padded sizes; the defaults pad to the largest real size.

## Tucker tensor trains

Complete program: [ragged_uniform_t3.py](../../examples/howdoi/ragged_uniform_t3.py)

[`ut3.from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3) and
[`ut3.to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3) are
inverses. The round trip only copies, so it returns the same numbers:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()

ux, masks = ut3.from_t3(x)
print(ux)
print(np.allclose(ut3.to_dense(ux, masks), X))
print(ut3.to_t3(ux, masks).corewise_equal(x))
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3)
True
True
```

`ux` holds two supercores, [`tucker_supercore`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.tucker_supercore) and
[`tt_supercore`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.tt_supercore), with the mode index first. The padded sizes are `N` for the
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

The ranks are the numbers of real slots, so they are read from the [masks](#t3toolbox.uniform.masks.UT3Masks), and are integer arrays rather than tuples:

```python
print(x.tucker_ranks, x.tt_ranks)          # ragged: tuples, from the sizes of the cores
print(masks.tucker_ranks, masks.tt_ranks)  # uniform: arrays, from the masks
```

```text
(3, 5, 2) (1, 3, 2, 1)
[3 5 2] [1 3 2 1]
```

### Choose the padded sizes

Pass `N`, `n` or `r` to pad wider than the default. The tensor and its ranks do not change; only
the padding grows:

```python
uz, z_masks = ut3.from_t3(x, N=16, n=8, r=6)
print(uz)
print(z_masks.tucker_ranks, z_masks.tt_ranks)
print(np.allclose(ut3.to_dense(uz, z_masks), X))
```

```text
UT3Supercores(shape=(10, 11, 12), N=16, n=8, r=6)
[3 5 2] [1 3 2 1]
True
```

There are two reasons to. Uniform T3s have to share `N`, `n` and `r` to be [stacked](#stacked-tucker-tensor-trains) or joined end to end.
(`direct_sum`, `elementwise_product`, `inner` and `allclose` take any two paddings.) And room above the present ranks lets them grow later while the arrays keep their sizes, so that
a compiled program is not compiled again ([one program for every set of ranks](numpy_jax.md#one-program-for-every-set-of-ranks)).

### Boundary TT ranks

`from_t3` keeps the boundary TT ranks as they are, so the cores that come back are the ones that went
in. To bring the boundary ranks to 1 first, squash the ragged train
([Boundary legs](../boundary_legs.md)):

```python
w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 2, 3))  # boundary TT ranks 2 and 3
W = w.to_dense()

w1 = ut3.to_t3(*ut3.from_t3(w))
w2 = ut3.to_t3(*ut3.from_t3(w.squash_tails()))
print(w1.tt_ranks, np.allclose(w1.to_dense(), W))
print(w2.tt_ranks, np.allclose(w2.to_dense(), W))
```

```text
(2, 3, 2, 3) True
(1, 3, 2, 1) True
```

## The real slots

Complete program: [ragged_uniform_slots.py](../../examples/howdoi/ragged_uniform_slots.py)

Every Tucker edge, every bond and both boundary legs of a uniform T3 have `n` or `r` slots, and the masks say which of them are real. What the other slots hold is arbitrary.
No result depends on it, as long as it is finite. Below, three of the edges of a T3 as rows of slots, `*` real and `.` padding:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

def show(name, masks):  # Tucker edge 0, bond 1, and the left boundary leg
    edges = masks.tucker_edge_mask[0], masks.tt_edge_mask[1], masks.tt_edge_mask[0]
    print('   '.join([name.ljust(12)] + [''.join('*' if real else '.' for real in edge).ljust(9) for edge in edges]).rstrip())

np.random.seed(0)
x, x_masks = ut3.randn((6, 7, 5), (2, 3, 2), (1, 2, 3, 1))
y, y_masks = ut3.randn((6, 7, 5), (2, 2, 3), (1, 2, 3, 1))
print(' ' * 15 + 'Tucker      bond        leg')
show('x', x_masks)
show('y', y_masks)
```

```text
               Tucker      bond        leg
x              **.         **.         *..
y              **.         **.         *..
```

**Widen and narrow.** Padding is added or dropped at the end of every edge. This is done to the arrays and to the masks:

```python
show('widened', x_masks.widened(n=5, r=4))                          # with x.widened(n=5, r=4)
show('narrowed', x_masks.widened(n=5, r=4).narrowed(n=3, r=3))
```

```text
widened        **...       **..        *...
narrowed       **.         **.         *..
```

**Add.** The direct sum puts the slots of `y` behind those of `x`. Where `x` has padding, a gap is left:

```python
s, s_masks = x.direct_sum(y), x_masks.direct_sum(y_masks)
show('direct sum', s_masks)
```

```text
direct sum     **.**.      **.**.      *..*..
```

**Multiply entry by entry.** Each slot of `x` is paired with each slot of `y`, and the pair is real where both are: the Kronecker product of the masks. A row
is the row of `y` once for each slot of `x`, left empty where that slot is padding:

```python
k, k_masks = x.elementwise_product(y), x_masks.kronecker(y_masks)
show('product', k_masks)
X, Y = ut3.to_dense(x, x_masks), ut3.to_dense(y, y_masks)
print(np.allclose(ut3.to_dense(s, s_masks), X + Y), np.allclose(ut3.to_dense(k, k_masks), X * Y))
```

```text
product        **.**....   **.**....   *........
True True
```

Gaps do no harm: every function reads the real slots through the masks, wherever they are.

**Close the boundary legs.** The legs grow with the bonds: that of the sum has two slots, one from each term. [`ut3.squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails) closes them, and one slot is left:

```python
s, s_masks = ut3.squash_tails(s, s_masks)
show('squashed', s_masks)
```

```text
squashed       **.**.      **.**.      *.....
```

**Compact.** [`ut3.compact`](#t3toolbox.uniform.tucker_tensor_train.compact) moves the real slots to the front, in their order. The tensor and the ranks stay, and nothing is recomputed. Then
there is padding at the end to drop:

```python
c, c_masks = ut3.compact(s, s_masks)
show('compacted', c_masks)
print(ut3.allclose(c, s, c_masks, s_masks))
n, r = int(c_masks.tucker_ranks.max()), int(c_masks.tt_ranks.max())
c, c_masks = c.narrowed(n=n, r=r), c_masks.narrowed(n=n, r=r)
print(c)
```

```text
compacted      ****..      ****..      *.....
True
UT3Supercores(shape=(6, 7, 5), N=7, n=5, r=6)
```

**Round.** [`ut3.t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd) makes new basis vectors, the most important one first, and keeps as many as you ask for. So its real slots come first too, and there
may be fewer. The padded sizes stay:

```python
t, t_masks, _, _ = ut3.t3svd(s, s_masks, max_tucker_ranks=3, max_tt_ranks=2)
show('t3svd', t_masks)
```

```text
t3svd          ***...      **....      *.....
```

**Make room for more.** [`masks.augmented`](#t3toolbox.uniform.masks.UT3Masks.augmented) adds real slots after the last one of every edge. Set the padding of the arrays to zero
first, so that the new slots hold zeros and the tensor stays ([Ranks](ranks.md#uniform-tucker-tensor-trains)):

```python
g_masks = t_masks.augmented((4, 4, 4), (1, 4, 3, 1))
show('augmented', g_masks)
print(np.allclose(ut3.to_dense(ut3.apply_masks(t, t_masks), g_masks), ut3.to_dense(t, t_masks)))
```

```text
augmented      ****..      ****..      *.....
True
```

**The boundary legs are different.** An interior edge belongs to the T3, and its slots can change places, since both cores beside it change together. Slot `k` of a boundary
leg is component `k` of what stands beyond the end of the chain, such as a closing vector. So `compact` and `t3svd` leave the legs alone:

```python
tt_edge_mask = x_masks.tt_edge_mask.copy()
tt_edge_mask[0] = [False, True, False]  # the left leg has its one real slot second
z_masks = ut3.UT3Masks(x_masks.tucker_edge_mask, tt_edge_mask)
show('leg moved', z_masks)
show('compacted', ut3.compact(x, z_masks)[1])
```

```text
leg moved      **.         **.         .*.
compacted      **.         **.         .*.
```

A frame has four kinds of edges, and [`UT3FrameMasks`](#t3toolbox.uniform.masks.UT3FrameMasks) a mask for each: down, up, left and right.
[Uniform masks vs ranks](../uniform_masks_vs_ranks.md) says more.

## Stacked Tucker tensor trains

Complete program: [ragged_uniform_stacked.py](../../examples/howdoi/ragged_uniform_stacked.py)

A stacked T3 converts the same way, and the stack axes go after the core index. The ranks become
one column per stack element. `to_t3` returns a tuple of unstacked T3s;
[`TuckerTensorTrain.stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack) puts them back
into one:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))

uxs, masks = ut3.from_t3(xs)
print(uxs)
print(uxs.tucker_supercore.shape, masks.tucker_ranks.shape)

tree = ut3.to_t3(uxs, masks)
print(type(tree).__name__, len(tree), tree[0].stack_shape)
print(np.allclose(t3t.TuckerTensorTrain.stack(tree).to_dense(), xs.to_dense()))
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3, stack_shape=(4,))
(3, 4, 5, 12) (3, 4)
tuple 4 ()
True
```

The tuple is there because a uniform stack can hold T3s of **different ranks**, which no ragged
stacked T3 can ([more](stacking.md#ranks-may-vary-across-a-uniform-stack)). Build one by stacking
[the arrays](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.stack) and [the masks](#t3toolbox.uniform.masks.UT3Masks.stack),
after padding every element to the same sizes:

```python
a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
b = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
ua, a_masks = ut3.from_t3(a)
ub, b_masks = ut3.from_t3(b, n=ua.n, r=ua.r)  # pad b like a

uab, ab_masks = ut3.UT3Supercores.stack((ua, ub)), ut3.UT3Masks.stack((a_masks, b_masks))
print(uab)
print(ab_masks.tucker_ranks)  # one column per element
print([t.tucker_ranks for t in ut3.to_t3(uab, ab_masks)])
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3, stack_shape=(2,))
[[3 2]
 [5 3]
 [2 2]]
[(3, 5, 2), (2, 3, 2)]
```

Padded differently, the two do not stack:

```python
try:
    ut3.UT3Supercores.stack((ua, ut3.from_t3(b)[0]))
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

[`ut3.from_t3tangent`](#t3toolbox.uniform.tangent_vectors.from_t3tangent) converts a
tangent vector, its frame and its coordinates together, and returns it with the masks of the frame.
[`ut3.to_t3tangent`](#t3toolbox.uniform.tangent_vectors.to_t3tangent) converts back. The result is
the same vector, still at the same point, so it adds to the original:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p = t3t.MANIFOLD.base_point(x)
u = t3t.MANIFOLD.randn(p.frame)  # a tangent vector at x
U = u.to_dense()

uu, masks = ut3.from_t3tangent(u)
print(uu.frame)
print(np.allclose(ut3.tangent_to_dense(uu, masks), U), ut3.is_gauged(uu, masks))

back = ut3.to_t3tangent(uu, masks)
print(np.allclose((back + u).to_dense(), 2 * U))
```

```text
UT3FrameSupercores(shape=(10, 11, 12), N=12, nD=5, nU=5, rL=3, rR=3)
True True
True
```

A frame has four kinds of edges (down, up, left, right), so it has five padded sizes: `N`, `nD`, `nU`,
`rL` and `rR`. `from_t3tangent` takes all five and pads the frame and the coordinates alike.
[Frames and coordinates](../frame_variations.md) describes the four.

The converted vector lives at the converted frame. A frame built from the uniform point instead
spans the same tangent space but in a different basis, so the two do not mix. Draw further uniform
vectors at `uu.frame`:

```python
q, q_masks = ut3.MANIFOLD.base_point(*ut3.from_t3(x))
other = ut3.MANIFOLD.randn(q.frame, q_masks)
try:
    ut3.tangent_add(uu, other, masks)
except ValueError:
    print('a sum of vectors at two frames raises ValueError')

v = ut3.MANIFOLD.randn(uu.frame, masks)
print(np.allclose(ut3.tangent_to_dense(ut3.tangent_add(uu, v, masks), masks), U + ut3.tangent_to_dense(v, masks)))
```

```text
a sum of vectors at two frames raises ValueError
True
```

A stack of tangent vectors comes back as a tuple of unstacked ones;
[`T3Tangent.stack_tangents`](#t3toolbox.tangent_vectors.T3Tangent.stack_tangents) restacks them:

```python
us = t3t.MANIFOLD.randn(p.frame, tangent_stack_shape=(3,))  # 3 tangent vectors at x
tree = ut3.to_t3tangent(*ut3.from_t3tangent(us))
print(len(tree), np.allclose(t3t.T3Tangent.stack_tangents(tree).to_dense(), us.to_dense()))
```

```text
3 True
```

### Frames and base points

The frame, the base point and a covector convert in the same way. A vector of the core space has no frame: it goes with the masks of its point, so its conversion
takes the uniform point and those masks:

```python
uf, f_masks = ut3.from_t3frame(p.frame)
up, p_masks = ut3.from_t3basepoint(p)
print(uf)
print(np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(up, p_masks)), x.to_dense()), ut3.base_point_is_consistent(up, p_masks))
print(type(ut3.to_t3frame(uf, f_masks)).__name__, type(ut3.to_t3basepoint(up, p_masks)).__name__)

g = t3t.T3Cotangent(p.frame, u.coordinates)  # some covector at x
print(np.allclose(ut3.to_t3cotangent(*ut3.from_t3cotangent(g)).to_vector(), g.to_vector()))

ux, x_masks = ut3.from_t3(x)
v = t3t.COREWISE.randn(x)                    # a change of the cores of x
uv = ut3.from_t3corewisetangent(v, ux, x_masks)
print(ut3.to_t3corewisetangent(uv, x_masks).allclose(v))
```

```text
UT3FrameSupercores(shape=(10, 11, 12), N=12, nD=5, nU=5, rL=3, rR=3)
True True
T3Frame T3BasePoint
True
True
```

## Weights

Complete program: [ragged_uniform_weights.py](../../examples/howdoi/ragged_uniform_weights.py)

[`UT3Weights.from_t3weights`](#t3toolbox.experimental.weights.UT3Weights.from_t3weights)
converts edge weights on a T3. Uniform weights hold their masks themselves, and these must be those of the T3 they weight, so
pad them like it, with `n=ux.n, r=ux.r`:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3
import t3toolbox.experimental.weights as t3w

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
weights = t3w.T3Weights(  # positive vectors as long as the ranks of x
    tucker_weights=tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks),
)

ux, masks = ut3.from_t3(x, n=8, r=6)
uw = t3w.UT3Weights.from_t3weights(weights, n=ux.n, r=ux.r)
print(uw)
print(np.isclose(t3w.ut3_weighted_norm(ux, uw, masks), t3w.t3_weighted_norm(x, weights)))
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
    t3w.ut3_weighted_norm(ux, t3w.UT3Weights.from_t3weights(weights), masks)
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
uu, f_masks = ut3.from_t3tangent(u)

ufw = t3w.UT3FrameWeights.from_t3frameweights(frame_weights)
print(ufw)
print(np.isclose(t3w.weighted_norm(uu, ufw, f_masks), t3w.weighted_norm(u, frame_weights)))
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
[`PackedVectors`](#t3toolbox.uniform.packed_vectors.PackedVectors) with the mode sizes it was packed from:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ux, masks = ut3.from_t3(x)
ww = [np.random.randn(7, N) for N in x.shape]  # 7 samples, one array per mode

pw = ut3.PackedVectors.pack(ww)
print(pw)
z = ut3.probe(ux, pw, masks)  # a PackedVectors too
print([zi.shape for zi in z.unpack()])
print(all(np.allclose(a, b) for a, b in zip(z.unpack(), x.probe(ww))))
print(np.allclose(ut3.apply(ux, pw, masks), x.apply(ww)))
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
print(packed_index.shape, np.allclose(ut3.entries(ux, packed_index, masks), x.entries(index)))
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

The functions of `t3toolbox.uniform` delegate to those in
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
from t3toolbox.backend.algebra import tv_operations, ufv_conversions, ufv_masking, ut3_conversions, utv_operations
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
print(np.allclose(utv_operations.utv_to_dense(*utv_operations.utv_apply_masks(uframe, uu, shape, frame_masks), shape), U))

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
(`d` from 4 to 32, TT ranks 32 and 128). The uniform form compiles faster on long chains, and does not compile again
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
most of the time, try uniform, padded once to the final ranks: with the masks as an argument, one program serves all the ranks
([uniform objects under jit](numpy_jax.md#uniform-objects-under-jit)). Padding costs run time: the work is that of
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
- [The uniform equivalence contract](../uniform_equivalence_contract.md): padding, packed vectors and rank-deficient points.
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

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3),
[`randn`](#t3toolbox.uniform.tucker_tensor_train.randn),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense),
[`allclose`](#t3toolbox.uniform.tucker_tensor_train.allclose),
[`squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails),
[`compact`](#t3toolbox.uniform.tucker_tensor_train.compact),
[`t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd),
[`apply_masks`](#t3toolbox.uniform.tucker_tensor_train.apply_masks),
[`probe`](#t3toolbox.uniform.tucker_tensor_train.probe),
[`apply`](#t3toolbox.uniform.tucker_tensor_train.apply),
[`entries`](#t3toolbox.uniform.tucker_tensor_train.entries).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`tucker_supercore`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.tucker_supercore),
[`tt_supercore`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.tt_supercore),
[`shape`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.shape),
[`N`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.N),
[`n`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.n),
[`r`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.r),
[`stack`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.stack),
[`direct_sum`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.direct_sum),
[`elementwise_product`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.elementwise_product),
[`widened`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.widened),
[`narrowed`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.narrowed).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`tucker_edge_mask`](#t3toolbox.uniform.masks.UT3Masks.tucker_edge_mask),
[`tt_edge_mask`](#t3toolbox.uniform.masks.UT3Masks.tt_edge_mask),
[`tucker_ranks`](#t3toolbox.uniform.masks.UT3Masks.tucker_ranks),
[`tt_ranks`](#t3toolbox.uniform.masks.UT3Masks.tt_ranks),
[`stack`](#t3toolbox.uniform.masks.UT3Masks.stack),
[`direct_sum`](#t3toolbox.uniform.masks.UT3Masks.direct_sum),
[`kronecker`](#t3toolbox.uniform.masks.UT3Masks.kronecker),
[`widened`](#t3toolbox.uniform.masks.UT3Masks.widened),
[`narrowed`](#t3toolbox.uniform.masks.UT3Masks.narrowed),
[`augmented`](#t3toolbox.uniform.masks.UT3Masks.augmented)

[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent):
[`coordinates`](#t3toolbox.tangent_vectors.T3Tangent.coordinates),
[`stack_tangents`](#t3toolbox.tangent_vectors.T3Tangent.stack_tangents),
[`weighted_norm`](#t3toolbox.experimental.weights.weighted_norm).
[`t3toolbox.uniform`](#t3toolbox.uniform):
[`from_t3tangent`](#t3toolbox.uniform.tangent_vectors.from_t3tangent),
[`to_t3tangent`](#t3toolbox.uniform.tangent_vectors.to_t3tangent),
[`from_t3cotangent`](#t3toolbox.uniform.tangent_vectors.from_t3cotangent),
[`to_t3cotangent`](#t3toolbox.uniform.tangent_vectors.to_t3cotangent),
[`from_t3frame`](#t3toolbox.uniform.tangent_vectors.from_t3frame),
[`to_t3frame`](#t3toolbox.uniform.tangent_vectors.to_t3frame),
[`from_t3basepoint`](#t3toolbox.uniform.tangent_vectors.from_t3basepoint),
[`to_t3basepoint`](#t3toolbox.uniform.tangent_vectors.to_t3basepoint),
[`base_point_to_ut3`](#t3toolbox.uniform.tangent_vectors.base_point_to_ut3),
[`base_point_is_consistent`](#t3toolbox.uniform.tangent_vectors.base_point_is_consistent),
[`tangent_to_dense`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense),
[`tangent_add`](#t3toolbox.uniform.tangent_vectors.tangent_add),
[`is_gauged`](#t3toolbox.uniform.tangent_vectors.is_gauged),
[`from_t3corewisetangent`](#t3toolbox.uniform.corewise_vectors.from_t3corewisetangent),
[`to_t3corewisetangent`](#t3toolbox.uniform.corewise_vectors.to_t3corewisetangent).
[`ut3.MANIFOLD`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry):
[`base_point`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point),
[`randn`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.randn).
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
Sample vectors. [`PackedVectors`](#t3toolbox.uniform.packed_vectors.PackedVectors):
[`pack`](#t3toolbox.uniform.packed_vectors.PackedVectors.pack),
[`unpack`](#t3toolbox.uniform.packed_vectors.PackedVectors.unpack).
[`packing`](#t3toolbox.backend.sampling.packing):
[`pack_vectors`](#t3toolbox.backend.sampling.packing.pack_vectors),
[`unpack_vectors`](#t3toolbox.backend.sampling.packing.unpack_vectors),
[`pack_index`](#t3toolbox.backend.sampling.packing.pack_index),
[`unpack_index`](#t3toolbox.backend.sampling.packing.unpack_index),
[`form_of`](#t3toolbox.backend.sampling.packing.form_of).
Sampling: [`probe`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe),
[`apply`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply),
[`entries`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries)

Checks: [`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense),
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense),
[`utv_to_dense`](#t3toolbox.backend.algebra.utv_operations.utv_to_dense),
[`utv_apply_masks`](#t3toolbox.backend.algebra.utv_operations.utv_apply_masks)
