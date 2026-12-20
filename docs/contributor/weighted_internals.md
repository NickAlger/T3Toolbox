# Weighted layer: implementation notes

For someone changing or extending the edge weights (`T3Weights`, `T3FrameWeights` and their uniform
twins) and wanting to know why they are built as they are. The user account is
[`../weighting.md`](../weighting.md).

| If you are asking | Read |
|---|---|
| Why two weight classes and not one? | [A tensor and a tangent have different edges](#two-classes-because-a-tensor-and-a-tangent-have-different-edges) |
| Which stack axes does a frame weight carry? | [A weight batches with the frame](#a-weight-batches-with-the-frame-and-is-absorbed-into-the-coordinates) |
| Does a uniform weight operation need to mask? | [The uniform weights](#the-uniform-weights) |
| Why is this function in an unexpected module? | [Placement](#placement) |
| Is a weighted `+`, or the Grasedyck–Kramer metric, planned? | [Not built yet](#not-built-yet) |

## Two classes, because a tensor and a tangent have different edges

`T3Weights` pairs with a `TuckerTensorTrain`; `T3FrameWeights` pairs with a tangent.

- **A T3 as a network** has two internal edge families: the Tucker-rank edges (`d` of them) and the TT
  bonds (`d+1`, the ends trivial). So a weight is `(tucker[d], tt[d+1])`, which is exactly what `t3svd`
  returns: the singular values are a `T3Weights`.
- **A tangent** is a sum of `d` diagrams, each with one coordinate core. The edges left of the coordinate
  are left-orthogonal (`rL`) and those right of it are right-orthogonal (`rR`). The four rank families
  (`nD`, `nU`, `rL`, `rR`) say which side of the coordinate an edge is on, and the shapes keep them apart
  (`rLₖ ≠ rRₖ` in general, so a left diagonal does not fit a right bond).

One class for both would need `up=None, left=right` in the plain case, which is harder to read than two
types that each say what they are.

## The tangent weight is a metric

The tangent weight is a metric on the coordinates, absorbed into `V` and `H`, with the frame
left orthonormal. The end cores `left[d-1]` and `right[0]` appear in no slot's network
([`../frame_variations.md`](../frame_variations.md)), so a tangent has `d` natural edges, matching its `d`
coordinate cores. The metric reading is also what Grasedyck–Kramer needs.

Keeping the frame orthonormal makes the weighted norm the corewise norm of the weight-scaled
coordinates: `O(ranks)`, with no doubled tensor. Absorbing into the frame instead would break its
orthonormality and send the weighted norm through the doubled-rank `tv_to_t3` embedding.

## A weight batches with the frame and is absorbed into the coordinates

These are two separate questions:

| Question | Answer for `T3FrameWeights` |
|---|---|
| What does it act on? | the **coordinates** (`up` → `V`; `down`, `left`, `right` → `H`) |
| What does it batch with? | the **frame**: the stack `C`, never the coordinates' `K + C` |

A metric is one per base point, shared by the `K` tangent vectors there. The leading `'...'` broadcasts
`C` over `K + C` because `C` is innermost ([`../batching_and_stacking.md`](../batching_and_stacking.md)).
So `fv_absorb_weights` accepts a `C`-stacked weight with a `K + C` stack of coordinates; the
canonical Grasedyck–Kramer weight `T3FrameWeights.from_t3weights(T3Weights.from_t3svd(x))` is
`C`-stacked. Reading the weight as carrying `K + C` has caused a real bug.

### Two checks, for two pairings

- **`fv_absorb_weights(coordinates, weights)`: the trailing rule, blind to the frame.** Its parse reads
  the weight's stack as the trailing part of the coordinates' stack, the same rule a `T3Tangent` applies to
  its frame and its coordinates, with the weight in the frame's place. It is blind to the frame because the
  coordinates are, and it has no frame to consult.
- **The tangent's weighted members: the exact stack, where the frame is present.** A `K + C` weight
  passes the trailing rule (it reads as `K + C` base points with one tangent each, a coherent object but
  not this frame's metric), so only where the frame is present is there enough information to refuse it.
  The parse of `T3Tangent.weighted_norm`, `weighted_inner` and `absorb_weights` (and their uniform twins)
  reads the weight's stack as the frame's `C`.

Checking the weight against the frame inside the backend absorption was considered and not taken: it
would add a second pairing pattern where the library has one, and tie the absorption to a frame it does
not have.

## The uniform weights

A uniform weight is the ragged weight padded for speed. It carries the edge masks of the object it
weights (a weight's edges are that object's edges), and it has no `shape`: weights live on the internal
edges only.

### Masking and weighting are kept apart

Masks and weights are different kinds of thing, even where the mechanics coincide: masks are boolean
structure (static aux, not differentiable, define the rank, do not change values); weights are float
parameters (traced leaves, differentiable, scale the contraction). For the same reason a float mask
doubling as an edge weight was rejected
([`uniform_rank_masks_rationale.md`](uniform_rank_masks_rationale.md)).

So the weighting functions call no masking function. Where both need the same mechanics, they share a
neutral helper in `backend/base/common.py`:

- `prefix_mask(ranks, pad)`: `arange(pad) < ranks[..., None]`;
- `require_concrete_masks`: the guard against a traced mask under `jit`
  (`tests/test_dispatch.py::TestTracedMaskGuard`). With `ValueHashedMasks` and `prefix_mask` it makes up
  what every uniform object's masks obey: concrete host arrays, compared by value, in prefix form where
  they are a prefix.

This separation costs nothing, because absorbing needs no mask (next).

### `absorb` needs no masking

`absorb` is a pointwise scale along each edge axis, not a reduction: real slot `i` of the output depends
only on slot `i` of the core and of the weight, so padding cannot reach a real slot. Padding in gives
padding out, which is don't-care. The reductions that follow (`weighted_norm`, `weighted_inner`) are the
plain uniform norm and inner product, which mask their own inputs. The same holds for `concatenate` and
`kronecker`: supercores are copied or multiplied entrywise, never reduced. An entry mask in `absorb`
would be dead work.

### `reciprocal` keeps the padding finite

A canonical weight's padding is zero, and `1/0 = inf`. Masking downstream works by multiplication, and
`0 × inf = nan`, which then spreads through every masked reduction. This is the main path, not a corner
case: the Grasedyck–Kramer metric is `UT3Weights.from_ut3svd(x).reciprocal()`.

`reciprocal` and `sqrt` use a double `where`: set the padding to `1`, apply the function, then set the
padding to `0` (`_ut3_map_real_weights`). Both halves matter. The inner one keeps the gradient finite (a
`nan` in an unused branch still propagates backward through a single `where`), and it also neutralizes
large finite garbage, so no separate entry mask is needed. `sqrt` needs it too: it is finite at `0` but
not differentiable there, and garbage padding can be negative.

A zero in a real slot is not guarded: a genuinely zero singular value gives `inf`, as in ragged. That is
real data, and clamping it would hide a rank-deficient point.

This is why a uniform weight carries masks: without them `reciprocal` cannot be right.

### `concatenate` and `kronecker`: the mask is one more weight

Treat the mask as a weight that holds 0s and 1s. What is needed is

```
weight_AB * mask_AB  ==  combine(weight_A * mask_A, weight_B * mask_B)
```

and it holds when the weights and the masks are combined the same way, because concatenation and the
Kronecker product both commute with the elementwise product (`kron(a∘p, b∘q) = kron(a, b) ∘ kron(p, q)`,
the mixed-product property). So each operation is one operation applied twice. That closure is also the
argument for boolean masks over integer ranks: an integer rank cannot express the strided result.

The risks are in ordering and axes:

1. **`kron` is a last-axis outer product that broadcasts the shared `(d,) + stack` prefix, not
   `np.kron`**, which would also take the Kronecker product of the mode and stack axes.
2. **The A-major order has to agree with any core operation it pairs with.** The uniform layer has
   `ut3_add` but no `ut3_mult`, so `ut3_kronecker_weights` is verified against the ragged oracle but has
   no uniform partner. A future `ut3_mult` has to pair indices the same way.

The output masks have gaps. Concatenation leaves a hole wherever an input had rank slack, and the real
set of `kron`, `{a*nB + b : mask_A[a] and mask_B[b]}`, is strided over the padded width, so even two
prefix inputs give holes. This costs the combines nothing; a consumer reads the mask rather than slicing
a prefix. It cannot be flattened: slot `a*nB + b` with `b >= rank_B` holds `wA[a] * <padding>`, so a
prefix mask of rank `rA·rB` would count padding as real data.

**Reading a gappy mask needs no `argwhere`.** Boolean indexing (`w[m]`) selects the real slots in
ascending order, on numpy, on jax eagerly, and under `jit`: the masks are host constants, so jax knows
the shape when it traces (`NonConcreteBooleanIndexError` comes only from a traced mask, which
`require_concrete_masks` rejects). The physical `shape` is a contiguous prefix, and is sliced.

### The one precondition the uniform layer adds

In ragged, a weight whose ranks do not match the object fails loudly, as an einsum shape error. Uniform
pads both to a common width, so a mismatched mask passes the shapes and corrupts silently: a weight whose
mask calls slot `i` padding has a canonical zero there, so absorbing it zeroes a real slot. So
`ut3_absorb_weights` and `ufv_absorb_weights` compare the masks and refuse a misfit; `ufv_absorb_weights`
takes the masks the coordinates are read through for that comparison.
Uniform coordinate add and subtract carry the same precondition
([`../uniform_masks_vs_ranks.md`](../uniform_masks_vs_ranks.md)).

## Placement

Both of these are forced by the code, not chosen:

- **`ufv_weighted_norm` and `ufv_weighted_inner` live in `utv_operations`**, not beside
  `ufv_absorb_weights` as their ragged twins live in `fv_operations`. They need `utv_corewise_inner`, and
  `utv_operations` already imports `ufv_operations`, so the ragged placement would be a circular import.
  Ragged has no such constraint: its `fv_` layer reaches a standalone `corewise` module.
- **The root-level free functions carry the family prefix** (`t3_absorb_weights`, `ut3_absorb_weights`,
  `fv_absorb_weights`, `ufv_absorb_weights`). Ragged or uniform times tensor or tangent gives four
  different operations; unprefixed, they would all be `absorb_weights` at the package root. A free
  function has no class namespace, so the prefix does that job
  ([`../naming_conventions.md`](../naming_conventions.md)).

## The module chooses the layer

The weighted free functions are parallel and module-scoped: nothing infers the layer from the argument.
The user chooses by working in one layer, and switches with the conversions.

`optimizers.py`'s `isinstance(x0, UniformTuckerTensorTrain)` is a different case: `newton_cg` is one
entry point called with whatever `x0` the user has, so it has no module to choose through.
`absorb_weights` has one.

## Not built yet

| What | Why it is reachable |
|---|---|
| Weighted `+`, `−`, scale and `⊙` as operations, and perhaps a thin container for `a + b`, `a.norm()` | Each reduces to a move that exists: add is direct-sum cores, `concatenate` weights (and a tail squash); `⊙` is Kronecker-combined cores and `kronecker` weights; inner, norm, apply, entries and probe are absorb then the plain operation. Each is a new free function, not a refactor. |
| The Grasedyck–Kramer `SingularValueRegularizer`, the intended consumer | With `M = W²`, `⟨x, Mx⟩ = ‖absorb(x, W)‖²` and `Mx = absorb(x, W²)`, so absorb into a tangent is its primitive: it builds `W` from the frame's singular values and calls absorb. Both layers have what it needs ([`fitting_internals.md`](fitting_internals.md#not-built-yet)). |

Weights on the external (physical-mode) edges are out of scope on purpose: those edges are of a
different character from the internal ones.
