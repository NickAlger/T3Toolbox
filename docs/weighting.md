# Weighting (edge weights)

> **Experimental.** This lives in `t3toolbox.experimental.weights`: it is tested like the rest of the library, but its interface may change
> in any release without notice. The examples write `import t3toolbox.experimental.weights as t3w`.

It is often useful to imagine **diagonal matrices inserted on the internal edges** of a Tucker tensor
train. Put the inverse singular values there and the norm of the weighted network penalises the
*less-informed* rank directions — the idea behind Grasedyck–Kramer preconditioning. This layer gives you
a lightweight data format for those diagonals, the ability to **absorb** them into cores, and the
weighted `norm` / `inner` (plus `concatenate` / `kronecker`). Two objects, one per geometry — and they
play two genuinely different roles:

| object | pairs with | role | absorbed into |
|---|---|---|---|
| `T3Weights` | `TuckerTensorTrain` | weights of a **tensor** (all internal edges) | the cores |
| `T3FrameWeights` | a tangent (`T3Tangent`) | a **metric** on the tangent coordinates | the coordinate cores |

> **Not to be confused with the weights of a fit.** A fitting batch's `block_weight` and `full_weight`
> scale the *measurements* in the misfit `½ Σ b² f² r²`, described in
> [`fitting_and_optimization.md`](fitting_and_optimization.md) §4.6. They are unrelated to this page: nothing
> here touches the objective, and nothing there touches a tensor's edges. Throughout the library, the plural
> `weights` and the `*Weights` classes always mean **edge** weights.

## `T3Weights` — a weighted tensor

A `TuckerTensorTrain` has two internal edge families: **Tucker-rank** edges `nᵢ` (`d` of them) and
**TT-bond** edges `rᵢ` (`d+1`, ends trivial). `T3Weights` holds one diagonal vector per edge —
`(tucker_weights[d], tt_weights[d+1])`, which is *exactly* the shape `t3svd` returns, so the singular
values are the canonical weight:

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.experimental.weights as t3w
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1))
>>> x, _, _ = x.t3svd()                    # the same tensor, on the cores its singular values belong to
>>> W  = t3w.T3Weights.from_t3svd(x)        # the singular values of x (unmodified)
>>> Wp = W.reciprocal()                    # inverse-σ (Grasedyck–Kramer) weighting; also .sqrt()
>>> xw = t3w.t3_absorb_weights(x, Wp)       # a plain TuckerTensorTrain: the fully-weighted network
>>> n  = t3w.t3_weighted_norm(x, Wp)        # = xw.norm(); the inserted diagonal is squared by the norm
>>> print(bool(np.allclose(n, xw.norm())))
True
>>> print(xw.shape == x.shape, xw.ranks == x.ranks)   # absorb is shape- and rank-preserving
True True
>>> y  = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 3), (1, 2, 3, 1)).t3svd()[0]
>>> W2 = t3w.T3Weights.from_t3svd(y)
>>> g  = t3w.t3_weighted_inner(x, W, y, W2)    # <absorb(x,W), absorb(y,W2)>  (same physical shape)
>>> print(bool(np.allclose(g, t3w.t3_absorb_weights(x, W).inner(t3w.t3_absorb_weights(y, W2)))))
True

```

`absorb` is shape-preserving (the diagonals fold into the cores). Convention: Tucker weights go into the
Tucker cores; TT-bond weights are absorbed leftward (the leftmost bond rightward into the first core).

**Absorb singular-value weights into the cores `t3svd` returns.** A weight multiplies the slots of a rank edge, and
slot `j` belongs to the `j`-th singular value only in those cores. Other cores of the same tensor with the same ranks
are accepted, since only the ranks and the stack are checked, and give a different, meaningless weighted tensor.

**The `+` / `⊙` duality.** Two ways to combine weighted tensors map onto two elementary vector operations
on the per-edge diagonals:

- `A.direct_sum(B)` → cores block-diagonal, every rank **adds** → weights **`concatenate`** (`W_A.concatenate(W_B)`).
- `A ⊙ B` (Hadamard) → cores Kronecker on internal legs, ranks **multiply** → weights **`kronecker`**
  (`W_A.kronecker(W_B)`).

So the weighted objects form a closed algebra (the weighted `+`/`⊙` operations themselves are not yet
packaged, but the primitives are here).

## `T3FrameWeights` — a metric on a tangent

For a tangent the natural object is a **Riemannian metric on the coordinates**: a reweighting of the `d`
coordinate directions (penalise the poorly-informed ones with `1/σ`). There are `d` weights per family —
one per coordinate core — in four families matching the tangent's rank types:

| family | weights | length |
|---|---|---|
| `down` | `H`'s Tucker (`nD`) leg | `d` |
| `up` | `V`'s complement (`nU`) leg | `d` |
| `left` | `H`'s left bond (`rL`) | `d` |
| `right` | `H`'s right bond (`rR`) | `d` |

```python
>>> import t3toolbox.tangent_vectors as bvf
>>> import t3toolbox.manifold as t3m
>>> p, ss_tucker, ss_tt = bvf.t3svd_orthogonal_representations(x)   # x at its frame in the T3-SVD gauge + x's σ's
>>> frame = p.frame
>>> tangent = t3m.MANIFOLD.randn(frame)                 # two tangent vectors there
>>> other   = t3m.MANIFOLD.randn(frame)
>>> W = t3w.T3FrameWeights.from_t3weights(t3w.T3Weights(ss_tucker, ss_tt))   # a metric: x's σ's, per coordinate of THIS frame
>>> n  = t3w.weighted_norm(tangent, W)            # absorb W into the coordinates V,H; take the coordinate norm
>>> g  = t3w.weighted_inner(tangent, other, W)    # one metric W; the same-frame precondition is checked
>>> vw = t3w.absorb_weights(tangent, W)           # the weighted tangent itself (vw.coordinate_norm() == n)
>>> print(bool(np.allclose(vw.coordinate_norm(), n)))
True
>>> print(bool(np.allclose(g, vw.coordinate_dot(t3w.absorb_weights(other, W)))))
True

```

**The gauge matters.** A singular-value metric is per *coordinate*, and the coordinates are the frame's
basis. `t3svd_orthogonal_representations` builds the frame with `already_left_orthogonal=True`, so its
Tucker basis *is* the singular basis the σ's belong to (and it costs one SVD, not two). The default
`t3_orthogonal_representations(x)` re-orthogonalizes the already-orthonormal Tucker factors, whose spectrum
is degenerate, and comes back rotated by an arbitrary orthogonal matrix — σ-weights applied on that frame
weight the wrong directions, silently.

The weights are absorbed into the **coordinate** cores (`up`→`V`, `down`/`left`/`right`→`H`); the frame
stays orthonormal and untouched, so this is `O(ranks)` and does not disturb the tangent space.
`t3w.absorb_weights(tangent, W)` returns the weighted tangent at the same frame — but note it is **not gauged**
(scaling the coordinates breaks the gauge, though not the frame's orthogonality), so use `corewise` ops on
it, or re-gauge with `T3Tangent.gauged()` for Hilbert–Schmidt semantics. (The backend
`weights_backend.fv_absorb_weights(coordinates, W.data)` returns the weighted coordinates.) All-ones
weights recover `tangent.coordinate_norm()`. The tangent is not gauged first, so the weighted norm depends on which
coordinates represent the vector, unlike `MANIFOLD.norm`; pass `tangent.gauged()` for one value for each vector. Like `T3Weights`, `T3FrameWeights` has `reciprocal` / `sqrt` /
`concatenate` / `kronecker` / `reverse` / `stack` / `unstack`.

**From a base-point weight.** `T3FrameWeights.from_t3weights(W)` builds a tangent metric from a
`T3Weights` — `down = up =` the Tucker weights, and `left` / `right` are the TT-bond weights sliced by the
`Hᵢ` bond convention (`left = tt[:-1]`, `right = tt[1:]`). So the **Grasedyck–Kramer metric from a point's
singular values** is one line:

```python
>>> import t3toolbox.tangent_vectors as bvf
>>> gk = t3w.T3FrameWeights.from_t3weights(t3w.T3Weights.from_t3svd(x)).reciprocal()
>>> print(gk.down_ranks, gk.up_ranks)              # down = up = the Tucker weights
(2, 2, 2) (2, 2, 2)
>>> print(gk.left_ranks, gk.right_ranks)           # left = tt[:-1], right = tt[1:]
(1, 2, 2) (2, 2, 1)

```

It pairs with a minimal-rank tangent at `x` (where the complement rank `nU` equals the Tucker rank, as for
`t3svd` output — see [`frame_variations.md`](frame_variations.md)).

**Shared Tucker factors.** Weighting composes with the shared-factor format
([`sharing.md`](sharing.md)) with one condition: absorbing keeps a tied T3 tied **iff the Tucker
weight vectors are equal within each sharing group** (Tucker weights scale the factors; TT-bond
weights are absorbed into the TT cores and never touch them). `W.has_shared_tucker_weights(sharing)`
checks that compatibility (non-enforcing — absorbing group-unequal weights is legal, it just unties
the result). `from_t3svd(x, sharing=…)` produces group-equal weights by construction, and the whole
weight algebra (`reciprocal`/`sqrt`/`concatenate`/`kronecker`) preserves group-equality.

## Batching

Every weight vector is `stack_shape + (rank,)`, one object holds a stack of weights, and **both classes
carry the base-point stack `C`** — never the tangent stack `K`. Every operation is a single broadcast
prefix, so stacking rides along for free.

- **`T3Weights`** batches like the `TuckerTensorTrain` it weights: stack `C`.
- **`T3FrameWeights`** batches like **`T3Frame`**: stack `C` — one metric per base point. This is worth
  pausing on, because the weight is *absorbed into* the coordinates (which carry `K + C`) while it *batches
  with* the frame. The two are different questions: a `K`-batch of tangents at one frame shares the **one**
  metric, and the leading `'...'` broadcasts `C` over `K + C` for free (`C` is innermost). So the
  Grasedyck–Kramer metric of a `C`-stacked point is `C`-stacked, and pairs directly with any `K`-stack of
  tangents there.

Pairing a `T3FrameWeights` with coordinates therefore follows the **same trailing-stack rule** as pairing a
`T3Frame` with them: the weight's stack must be the trailing (inner) part of the coordinate stack. Like the
coordinates, that check is blind to the frame — so at the tangent level, where the frame *is* present, the
stricter `weights.stack_shape == frame.stack_shape` is enforced (a `K + C`-stacked weight would otherwise
silently weight one frame's `K` tangents with `K` different metrics). See
[`batching_and_stacking.md`](batching_and_stacking.md).

## On the uniform layer

`UT3Weights` is the uniform mirror of `T3Weights` — the same weights, padded for `jit`/GPU. It is *the
ragged weight, padded*: `to_ragged(op_uniform(to_uniform(W))) == op_ragged(W)`, as for every uniform op
([`uniform_equivalence_contract.md`](uniform_equivalence_contract.md)). It holds two weight supercores
plus **the same edge masks as the train it weights** (a weight's edges *are* the tensor's edges), and
carries no `shape` — weights live only on internal edges.

```python
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
>>> W  = t3w.UT3Weights.from_ut3svd(ux)          # or .from_t3weights(ragged_W, n=ux.n, r=ux.r)
>>> gk = W.reciprocal()                          # inverse-σ; also .sqrt() / .concatenate() / .kronecker()
>>> n  = t3w.ut3_weighted_norm(ux, gk)           # + absorb_weights / weighted_inner
>>> print(bool(np.allclose(n, t3w.t3_weighted_norm(x, t3w.T3Weights.from_t3svd(x).reciprocal()))))
True

```

Three differences from ragged are worth knowing, and none of them are ports-in-progress:

- **The masks must match.** Ragged catches a rank mismatch as a shape error; uniform pads both sides to a
  common width, so a mismatched weight would *silently* zero a real slot. So `ut3_absorb_weights` compares
  the masks and refuses a misfit, and every `(train, weights)` op goes through it — the one precondition
  uniform adds. `UT3Weights.from_ut3svd(ux)` has the widths of `ux`, so it pairs with `ux` when the ranks of
  `ux` are minimal, however wide the padding. As a metric on tangents it pairs with the frame of `ux` when
  `ux.n` is at most `N` and `ux.r**2` (they bound the widths of a frame); otherwise, narrow `ux` first
  (`ux.narrowed(n=, r=)`).
- **`reciprocal` guards the padding.** The padding is a canonical zero, and `1/0 = inf` would poison every
  masked reduction downstream (`0 × inf = nan`). Real-slot zeros are deliberately *not* guarded: a zero
  singular value is real data, and clamping it would hide a rank-deficient point.
- **`concatenate` / `kronecker` produce gappy masks.** Ranks add / multiply as usual, but the real slots
  stop being a prefix ([`uniform_masks_vs_ranks.md`](uniform_masks_vs_ranks.md)). Expected and correct; the
  T3-SVD re-canonicalizes. The ops themselves need no mask cleverness — combining the weights and combining
  the masks *the same way* is exactly right, because both concatenation and the Kronecker product commute
  with elementwise multiply.

**With `t3toolbox.uniform`**, where a T3 is held as arrays and masks apart, the weights keep their masks and the function is given those
of the T3, or of the frame for a tangent. They are compared here too:

```python
>>> import t3toolbox.uniform as ut3_apart
>>> y, masks, ss_tucker, ss_tt = ut3_apart.t3svd(*ut3_apart.from_t3(x))
>>> gk = t3w.UT3Weights(ss_tucker, ss_tt, masks).reciprocal()
>>> print(bool(np.allclose(t3w.ut3_weighted_norm(y, gk, masks), n)))
True

```

The masks are numpy arrays and constants of a compiled program, so other ranks compile again.

`UT3FrameWeights` mirrors `T3FrameWeights` the same way (the arithmetic; not `reverse`/`stack`/`unstack`),
and the frame-like batching is where it earns its keep: the metric carries the frame stack `C`, so the singular-value metric of a `C`-stacked point pairs
directly with a `K`-stack of tangents there, broadcasting over `K` for free.

```python
>>> import t3toolbox.uniform_tangent_vectors as ubvf
>>> import t3toolbox.manifold as t3m
>>> xs  = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2,))
>>> uxs = ut3.UniformTuckerTensorTrain.from_t3(xs)                   # C = 2 base points
>>> p, _, _ = ubvf.ut3svd_orthogonal_representations(uxs)           # the T3-SVD gauge, as in ragged
>>> frame = p.frame
>>> gk = t3w.UT3FrameWeights.from_ut3weights(t3w.UT3Weights.from_ut3svd(uxs)).reciprocal()
>>> tangent = t3m.MANIFOLD.randn(frame, tangent_stack_shape=(3,))            # K = 3 tangents at each base point
>>> n  = t3w.weighted_norm(tangent, gk)     # + weighted_inner / absorb_weights; gk.stack_shape == frame.stack_shape
>>> print(gk.stack_shape == frame.stack_shape)   # the metric is FRAME-like: it carries C, not K + C
True
>>> print(n.shape)                               # ...and broadcasts over K for free: K + C
(3, 2)

```

## Scope

Shipped: the two ragged weight classes, `absorb`, `weighted_norm` / `weighted_inner`, `concatenate` /
`kronecker`, `from_t3svd` / `from_t3weights`, `reverse` / `stack` / `unstack`; and the uniform mirror —
`UT3Weights` and `UT3FrameWeights` with the same arithmetic (`absorb`, `weighted_norm` / `weighted_inner`,
`reciprocal` / `sqrt`, `concatenate` / `kronecker`), plus `from_ut3svd` / `from_ut3weights` and the
ragged↔uniform conversions. Not yet packaged (but reachable from these primitives): weighted `+` / `−` / scale / `⊙` as
operations, and the **Grasedyck–Kramer singular-value regularizer** — a `SingularValueRegularizer` that
builds `W` from the frame's singular values and applies it through the `T3FrameWeights` metric (see the
regularization notes). Both layers now have everything that regularizer needs.
