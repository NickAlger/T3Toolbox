# How do I close the boundary legs of a tangent vector?

[← All "How do I ...?" pages](index.md)

Close it with the vectors that close its base point: `u.to_dense(a, b)`. If `x.to_dense(a, b)` is the tensor you
work with, then `u.to_dense(a, b)` is the direction in which that tensor moves when `x` moves along `u`.

**If the TT ranks of your T3 start and end with 1, you can stop here.** There is nothing to close, and every method does the right thing by
default, but for one: the T3 of a tangent vector, `u.to_t3()`, is closed with the vectors of [`u.to_t3_boundaries()`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_boundaries). You need this page when a T3 is a piece of a larger network, so that its first and last TT ranks, its
[boundary legs](../boundary_legs.md), are larger than 1, and the rest of the network supplies the vectors `a` and `b` at its two ends.

| To do | [Ragged](#close-a-tangent-vector) | [Uniform](#uniform-tangent-vectors) | [Ragged backend](#backend-ragged-frames-and-coordinates) | [Uniform backend](#backend-uniform-frames-and-coordinates) |
|---|---|---|---|---|
| The dense tensor, closed | [`u.to_dense(a, b)`](#t3toolbox.tangent_vectors.T3Tangent.to_dense) | [`ut3.tangent_to_dense(u, masks, a, b)`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense) | [`tv_to_dense(frame, u, a, b)`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense) | `ut3_to_dense(z, shape, left, right)`, with `z`, `left`, `right` from the rows below |
| Leave a leg open, as an axis | `u.to_dense('open', b)` | `ut3.tangent_to_dense(u, masks, 'open', b)` | `tv_to_dense(frame, u, 'open', b)` | `ut3_to_dense(z, shape, 'open', right)`: the leg has [both blocks](#uniform-tangent-vectors) |
| Sample it, closed, with no dense tensor | [`u.apply(ww, incoming_left=a, incoming_right=b)`](#t3toolbox.tangent_vectors.T3Tangent.apply); `probe` and `entries` likewise | [`ut3.tangent_apply(u, ww, masks, incoming_left=a, incoming_right=b)`](#t3toolbox.uniform.tangent_sampling.tangent_apply); `tangent_probe` and `tangent_entries` likewise | [`tv_apply(frame, u, ww, incoming_left=a, incoming_right=b)`](#t3toolbox.backend.sampling.apply.tv_apply) | [`utv_apply(frame, u, ww, incoming_left=a, incoming_right=b)`](#t3toolbox.backend.sampling.utv_sampling.utv_apply) |
| Contract `a` and `b` into the vector | [`u.squash_tails(a, b)`](#t3toolbox.tangent_vectors.T3Tangent.squash_tails) | [`ut3.tangent_squash_tails(u, masks, a, b)`](#t3toolbox.uniform.tangent_vectors.tangent_squash_tails) | [`tv_squash_tails(frame, u, a, b)`](#t3toolbox.backend.algebra.tv_operations.tv_squash_tails) | [`utv_squash_tails(frame, u, a, b)`](#t3toolbox.backend.algebra.utv_operations.utv_squash_tails) |
| Convert to a T3 | [`u.to_t3()`](#t3toolbox.tangent_vectors.T3Tangent.to_t3) | [`ut3.tangent_to_ut3(u, masks)`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3) | [`tv_to_t3(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) | [`utv_to_ut3(frame, u)`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3) |
| What closes that T3 | [`u.to_t3_boundaries(a, b)`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_boundaries) | [`ut3.tangent_to_ut3_boundaries(u, a, b)`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3_boundaries) | [`tv_to_t3_boundaries(frame, u, a, b)`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3_boundaries) | [`utv_to_ut3_boundaries(frame, u, a, b)`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3_boundaries) |

The last row is the trap: the T3 of a tangent vector is *not* closed by `a` and `b` themselves
([why](#split-a-tangent-vector-into-two-pieces)).

Other tasks on this page: [the closing vectors change too](#when-the-closing-vectors-change-too),
[inner products and projections for the closed tensor](#inner-products-and-projections-for-the-closed-tensor),
[split the work between two pieces](#split-a-tangent-vector-into-two-pieces), and
[use code that is not from this library](#use-code-from-elsewhere).

## Close a tangent vector

Complete program: [closing_tangents_ragged.py](../../examples/howdoi/closing_tangents_ragged.py)

A piece of a network, with legs of sizes 2 and 3, and what the rest of the network sends into them:

```python
import numpy as np
import t3toolbox as t3t

MANIFOLD = t3t.MANIFOLD
np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))  # shape, Tucker ranks, TT ranks
a, b = np.random.randn(2), np.random.randn(3)

p = MANIFOLD.base_point(x)
u = MANIFOLD.randn(p.frame)
U = u.to_dense(a, b)
print(U.shape)
```

```text
(10, 11, 12)
```

It is the derivative of the closed tensor. Step along `u`, close the new point with the same `a` and `b`, and compare:

```python
s = 1e-6
moved = MANIFOLD.retract(p, s * u)
print(moved.tt_ranks)  # the legs are kept
print(np.allclose((moved.to_dense(a, b) - x.to_dense(a, b)) / s, U, atol=1e-3))
```

```text
(2, 3, 4, 3)
True
```

So nothing has to be recomputed when the point moves: `a` and `b` close `x`, every tangent vector at `x`, the retracted point, and a vector
[transported](tangent_vectors.md#transport) there.

On a [stack](stacking.md) of base points a closing vector is one for all, or one for each point, with the stack in front.

With no arguments, the legs are closed with ones, which is rarely what you want on a wide leg:

```python
print(np.allclose(u.to_dense(), u.to_dense(np.ones(2), np.ones(3))))
print(u.to_dense('open', b).shape)  # or leave a leg open: it is an axis
```

```text
True
(2, 10, 11, 12)
```

### Sample it without the dense tensor

`apply`, `probe` and `entries` take the same two vectors under the names `incoming_left` and `incoming_right`:

```python
ww = [np.random.randn(5, N) for N in x.shape]  # 5 samples, one vector for each mode
z = u.apply(ww, incoming_left=a, incoming_right=b)
print(z.shape, np.allclose(z, np.einsum('ijk,wi,wj,wk->w', U, *ww)))
```

```text
(5,) True
```

### When the closing vectors change too

If the rest of the network moves as well, `a` and `b` have derivatives of their own, `da` and `db`. The product rule has one
term for each thing that moves:

```python
da, db = np.random.randn(2), np.random.randn(3)
dX = x.to_dense(da, b) + u.to_dense(a, b) + x.to_dense(a, db)
fd = (moved.to_dense(a + s * da, b + s * db) - x.to_dense(a, b)) / s
print(np.allclose(fd, dX, atol=1e-3))
```

```text
True
```

### Inner products and projections for the closed tensor

`MANIFOLD.inner`, `riesz`, `project_ambient` and `transport` work with the tensor whose legs are **open**: a leg is summed over like a mode.
For the closed tensor they give another number:

```python
v = MANIFOLD.randn(p.frame)
V = v.to_dense(a, b)
legs = ('open', 'open')
print(np.isclose(MANIFOLD.inner(u, v), np.sum(u.to_dense(*legs) * v.to_dense(*legs))))
print(np.isclose(MANIFOLD.inner(u, v), np.sum(U * V)))
```

```text
True
False
```

If the closed tensor is the one you care about, close first, and then do geometry: contract `a` and `b` into the point, take the frame there, and
move the vectors to it.

```python
pc = MANIFOLD.base_point(x.squash_tails(a, b))
uc, vc = (MANIFOLD.transport(w.squash_tails(a, b), pc.frame) for w in (u, v))
print(pc.frame.left_ranks[0], pc.frame.right_ranks[-1])  # no legs left to close
print(np.allclose(uc.to_dense(), U), np.isclose(MANIFOLD.inner(uc, vc), np.sum(U * V)))
```

```text
1 1
True True
```

This is also what to do before a fit: the optimizers take a T3 whose legs have size 1.

### Split a tangent vector into two pieces

To compute with the two halves of a chain separately, convert to a T3 and cut that. Its legs are not those of `u`, so let
[`to_t3_boundaries`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_boundaries) make its closing vectors from yours. Close each piece
at its own end, leave the cut open, and join the results along it:

```python
z = u.to_t3()
left, right = u.to_t3_boundaries(a, b)
print(z.tt_ranks, np.allclose(z.to_dense(left, right), U))

first, second = z.segment(0, 1), z.segment(1, 3)
F, S = first.to_dense(left, 'open'), second.to_dense('open', right)
print(F.shape, S.shape)
print(np.allclose(np.einsum('iq,qjk->ijk', F, S), U))
```

```text
(4, 6, 8, 6) True
(10, 6) (6, 11, 12)
True
```

The bond at the cut is twice as wide as that of `x`, and its two halves mean different things. In the first half, the
piece on the left has not moved, so the movement is still to come; in the second half, it has:

```python
r = p.frame.left_ranks[1]
print(r, p.frame.right_ranks[1])
moves_later = np.einsum('iq,qjk->ijk', F[:, :r], S[:r])
moved_before = np.einsum('iq,qjk->ijk', F[:, r:], S[r:])
print(np.allclose(moves_later + moved_before, U))
```

```text
3 3
True
```

The two ends of `z` are cuts like any other, between this chain and the rest of the network, so they have the same two halves. At the left end nothing
of this chain has moved yet, so `a` goes in the first half, and at the right end something has, so `b` goes in the second. The other halves are for a
movement of the rest of the network, here zero:

```python
print(np.array_equal(left, [*a, 0, 0]), np.array_equal(right, [0, 0, 0, *b]))
print(np.allclose(z.to_dense(), u.to_dense()))  # ones on both halves: wrong, and nothing raises
```

```text
True True
False
```

The pieces of the vector itself, `u.segment(0, 1)` and `u.segment(1, 3)`, are tangent vectors of the two pieces of the point. Their T3s have the same
two halves at the cut, and join to the same tensor:

```python
F, S = u.segment(0, 1).to_t3().to_dense(left, 'open'), u.segment(1, 3).to_t3().to_dense('open', right)
print(np.allclose(np.einsum('iq,qjk->ijk', F, S), U))
```

```text
True
```

## Uniform tangent vectors

Complete program: [closing_tangents_uniform.py](../../examples/howdoi/closing_tangents_uniform.py)

Everything above has its counterpart on the uniform layer, where the masks of the frame stand beside the vector. One thing differs: a closing vector
has an entry for every slot of the padded leg, so pad a ragged one:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))
ux, x_masks = ut3.from_t3(x)
print(ux.r)  # every bond, and each leg, is this wide

a, b = np.random.randn(2), np.random.randn(3)
ua, ub = (np.pad(c, (0, ux.r - len(c))) for c in (a, b))
print(np.allclose(ut3.to_dense(ux, x_masks, ua, ub), x.to_dense(a, b)))

p, masks = ut3.MANIFOLD.base_point(ux, x_masks)  # masks: those of the frame, for everything at the point
u = ut3.MANIFOLD.randn(p.frame, masks)
U = ut3.tangent_to_dense(u, masks, ua, ub)
print(U.shape)
```

```text
4
True
(10, 11, 12)
```

The T3 of a tangent vector, [`ut3.tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3), has legs that are two blocks wide, as on the ragged layer. Let
[`ut3.tangent_to_ut3_boundaries`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3_boundaries) make its closing vectors from yours:

```python
z, z_masks = ut3.tangent_to_ut3(u, masks)
left, right = ut3.tangent_to_ut3_boundaries(u, ua, ub)
print(ux.r, z.r)
print(np.allclose(ut3.to_dense(z, z_masks, left, right), U))
```

```text
4 8
True
```

They are `(a, 0)` and `(0, b)`: `a` goes in the **first** block and `b` in the **second**. That follows from the movement: with `L`, `H`, `R` the cores
before, at and after the one that moves (Tucker cores left out),

```text
    a H R R b  +  a L H R b  +  a L L H b   =   [a, 0] [L, H] [L, H] [L, H] [0]
                                                       [0, R] [0, R] [0, R] [b]
```

A chain starts in the first block, where nothing has moved, and must end in the second, where something has. With both vectors in the first
block, or with ones on both blocks, which is what `ut3.to_dense(z, z_masks)` closes with, the result is another tensor, and **nothing raises**:

```python
r = u.frame.rL
print(np.array_equal(left[:r], ua), np.array_equal(right[r:], ub))
wrong = np.concatenate([ub, np.zeros(r)])
print(np.allclose(ut3.to_dense(z, z_masks, left, wrong), U))
print(np.allclose(ut3.to_dense(z, z_masks), ut3.tangent_to_dense(u, masks)))
```

```text
True True
False
False
```

The other block of each leg is in use too. It is for a change of the closing vector: where `a` and `b` move as well, along `da` and `db`
([above](#when-the-closing-vectors-change-too)), the chain is closed by `(a, da)` and `(db, b)`. In `(a, 0)` and `(0, b)` the zeros say that they do not
move. For the dense tensor alone, `ut3.tangent_to_dense(u, masks, a, b)` takes `a` and `b` and does this itself.

### Join it to something else

Where the T3 of a tangent vector meets another object on the legs of `x`, in a projection or an inner product with open legs, ask for the matrices in
place of the vectors, with `'open'`. They are `(I, 0)` and `(0, I)`:

```python
E_left, E_right = ut3.tangent_to_ut3_boundaries(u, 'open', 'open')
print(E_left.shape, np.allclose(ua @ E_left, left), np.allclose(ub @ E_right, right))

back = ut3.MANIFOLD.project_ambient(u.frame, z, masks, z_masks, left_boundary=E_left, right_boundary=E_right)
print(ut3.tangent_allclose(back, u, masks))

legs = ('open', 'open')
print(np.isclose(ut3.inner(ux, z, x_masks, z_masks, E_left, E_right),
                 np.sum(ut3.to_dense(ux, x_masks, *legs) * ut3.tangent_to_dense(u, masks, *legs))))
```

```text
(4, 8) True True
True
True
```

[`transport`](tangent_vectors.md#transport) does this itself. The derivative of a T3 along its own cores,
[`ut3.pushforward(x, w, masks)`](#t3toolbox.uniform.corewise_vectors.pushforward), is a chain of the same form, and
[`ut3.pushforward_boundaries(x, w, a, b)`](#t3toolbox.uniform.corewise_vectors.pushforward_boundaries) gives what closes it.

## Use code from elsewhere

Complete program: [closing_tangents_elsewhere.py](../../examples/howdoi/closing_tangents_elsewhere.py)

The order of the two blocks is a convention. Exchange them in every core and in both closing vectors, and the tensor is the same:

```text
    this library:     [a, 0] [L, H] ... [L, H] [0]          the other order:     [0, a] [R, 0] ... [R, 0] [b]
                             [0, R]     [0, R] [b]                                      [H, L]     [H, L] [0]
```

Both are in use, in papers and in code. So before you pass such cores between this library and another, or close cores that somebody else built,
find out which order they are in. In either one, `a` and `b` go in *different* blocks.

To tell from the cores, look for the zero block of an interior TT core. Here it is at the lower left:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))
a, b = np.random.randn(2), np.random.randn(3)
frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)
z = u.to_t3()
G = z.tt_cores[1]                                      # an interior core: (left bond, Tucker leg, right bond)
i, j = frame.left_ranks[1], frame.left_ranks[2]        # where the second block begins, on its two bonds
print(np.any(G[i:, :, :j]), np.any(G[:i, :, j:]))      # lower left, upper right
```

```text
False True
```

To convert, exchange the blocks of every bond, the two legs included:

```python
def exchange(c, axis, r):  # r: the size of the first block
    first, second = np.split(c, [r], axis=axis)
    return np.concatenate([second, first], axis=axis)

r = frame.left_ranks  # the first block of each bond, legs included
other = t3t.TuckerTensorTrain(z.tucker_cores, tuple(exchange(exchange(G, 0, r[k]), 2, r[k + 1]) for k, G in enumerate(z.tt_cores)))
G = other.tt_cores[1]
i, j = frame.right_ranks[1], frame.right_ranks[2]
print(np.any(G[i:, :, :j]), np.any(G[:i, :, j:]))      # now the zeros are at the upper right
left, right = u.to_t3_boundaries(a, b)
print(np.allclose(other.to_dense(exchange(left, 0, r[0]), exchange(right, 0, r[-1])), u.to_dense(a, b)))
```

```text
True False
True
```

The closing vectors are exchanged too: `(0, a)` and `(b, 0)`. Code that keeps only the block that `a` or `b` is in, at each end, is closed by `a` and
`b` themselves.

## Backend, ragged frames and coordinates

Complete program: [closing_tangents_backend_ragged.py](../../examples/howdoi/closing_tangents_backend_ragged.py)

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.sampling.apply import tv_apply

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))
a, b = np.random.randn(2), np.random.randn(3)
point = t3t.MANIFOLD.base_point(x).frame
frame = point.data                             # (down, up, left, right)
u = t3t.MANIFOLD.randn(point).coordinates      # (tucker_coordinates, tt_coordinates)

U = tv_operations.tv_to_dense(frame, u, a, b)
print(U.shape, tv_operations.tv_to_dense(frame, u, 'open', b).shape)

z = tv_operations.tv_to_t3(frame, u)
left, right = tv_operations.tv_to_t3_boundaries(frame, u, a, b)  # (a, 0) and (0, b)
print(np.allclose(t3_to_dense(z, left, right), U))

ww = [np.random.randn(5, N) for N in x.shape]
print(np.allclose(tv_apply(frame, u, ww, incoming_left=a, incoming_right=b), np.einsum('ijk,wi,wj,wk->w', U, *ww)))

closed_frame, closed_u = tv_operations.tv_squash_tails(frame, u, a, b)
print(np.allclose(tv_operations.tv_to_dense(closed_frame, closed_u), U))
```

```text
(10, 11, 12) (2, 10, 11, 12)
True
True
True
```

After `tv_squash_tails` the frame is no longer orthonormal. For inner products, take the frame of the closed point and project onto it, as in
[the frontend](#inner-products-and-projections-for-the-closed-tensor).

## Backend, uniform frames and coordinates

Complete program: [closing_tangents_backend_uniform.py](../../examples/howdoi/closing_tangents_backend_uniform.py)

The raw cores that [`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3) returns have two blocks on every leg, and both are in use.
Close them with the vectors of [`utv_to_ut3_boundaries`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3_boundaries), and
never with the default ones, which would add up both blocks:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra import utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))
ux, x_masks = ut3.from_t3(x)
a, b = (np.pad(np.random.randn(k), (0, ux.r - k)) for k in (2, 3))
p, p_masks = ut3.MANIFOLD.base_point(ux, x_masks)
frame = p.frame.supercores                     # (down, up, left, right)
shape, frame_masks = p.shape, p_masks.data
tangent = ut3.MANIFOLD.randn(p.frame, p_masks)
u = tangent.coordinates                        # (tucker_coordinates, tt_coordinates)

z = utv_operations.utv_to_ut3(frame, u)
left, right = utv_operations.utv_to_ut3_boundaries(frame, u, a, b)
U = ut3_to_dense(z, shape, left, right)
print(U.shape, np.allclose(U, ut3.tangent_to_dense(tangent, p_masks, a, b)))
print(np.allclose(ut3_to_dense(z, shape), ut3.tangent_to_dense(tangent, p_masks)))  # ones on both blocks: wrong
```

```text
(10, 11, 12) True
False
```

The masks of `z`, from [`utv_to_ut3_masks`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3_masks), mark both blocks of each leg as well. So with the
masks applied it is closed by the same vectors, and not by ones:

```python
masks = utv_operations.utv_to_ut3_masks(frame_masks)
print(masks[1][0].astype(int).tolist(), masks[1][-1].astype(int).tolist())  # the left leg, the right leg
masked = ut3_apply_masks(z, shape, masks)
print(np.allclose(ut3_to_dense(masked, shape, left, right), ut3.tangent_to_dense(tangent, p_masks, a, b)))
print(np.allclose(ut3_to_dense(masked, shape), ut3.tangent_to_dense(tangent, p_masks)))
```

```text
[1, 1, 0, 0, 1, 1, 0, 0] [1, 1, 1, 0, 1, 1, 1, 0]
True
False
```

## See also

- [Boundary legs](../boundary_legs.md): what every function does with a leg, messages between pieces, and the reasons
- [How do I work with tangent vectors?](tangent_vectors.md)
- [How do I take slices of modes, join T3s and reverse the mode order?](modes.md)
- [← All "How do I ...?" pages](index.md)

## API reference

Frontend. [`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent):
[`to_dense`](#t3toolbox.tangent_vectors.T3Tangent.to_dense),
[`to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3),
[`to_t3_boundaries`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_boundaries),
[`apply`](#t3toolbox.tangent_vectors.T3Tangent.apply),
[`squash_tails`](#t3toolbox.tangent_vectors.T3Tangent.squash_tails),
[`segment`](#t3toolbox.tangent_vectors.T3Tangent.segment).
[`t3toolbox.uniform`](#t3toolbox.uniform):
[`tangent_to_dense`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense),
[`tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3),
[`tangent_to_ut3_boundaries`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3_boundaries),
[`tangent_squash_tails`](#t3toolbox.uniform.tangent_vectors.tangent_squash_tails),
[`tangent_allclose`](#t3toolbox.uniform.tangent_vectors.tangent_allclose),
[`tangent_apply`](#t3toolbox.uniform.tangent_sampling.tangent_apply),
[`pushforward`](#t3toolbox.uniform.corewise_vectors.pushforward),
[`pushforward_boundaries`](#t3toolbox.uniform.corewise_vectors.pushforward_boundaries),
[`inner`](#t3toolbox.uniform.tucker_tensor_train.inner),
[`ut3.MANIFOLD.project_ambient`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.project_ambient).
`MANIFOLD`:
[`retract`](#t3toolbox.manifold.ManifoldGeometry.retract),
[`transport`](#t3toolbox.manifold.ManifoldGeometry.transport),
[`project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient),
[`inner`](#t3toolbox.manifold.ManifoldGeometry.inner)

Backend. [`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense),
[`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3),
[`tv_to_t3_boundaries`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3_boundaries),
[`tv_squash_tails`](#t3toolbox.backend.algebra.tv_operations.tv_squash_tails).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3),
[`utv_to_ut3_boundaries`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3_boundaries),
[`utv_to_ut3_masks`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3_masks),
[`utv_squash_tails`](#t3toolbox.backend.algebra.utv_operations.utv_squash_tails).
[`tv_apply`](#t3toolbox.backend.sampling.apply.tv_apply),
[`utv_apply`](#t3toolbox.backend.sampling.utv_sampling.utv_apply)
