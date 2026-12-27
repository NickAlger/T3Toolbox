# Rank masks: why they exist, and why they are boolean

For someone who wonders whether the uniform layer's masks could be dropped, or stored as integer
ranks, position lists or float weights: usually someone weighing a simplification. How the masks
behave, for a user, is [`../uniform_masks_vs_ranks.md`](../uniform_masks_vs_ranks.md); what a
stacked uniform T3 represents is [`../uniform_ranks_and_varieties.md`](../uniform_ranks_and_varieties.md).

## Why the masks cannot be dropped

### What they do

A uniform Tucker tensor train pads each edge to a common size, so that a whole stack of T3s lives in
one array that `lax.scan` can sweep. A mask marks which slots of each edge are real: canonically the
prefix `[0, rank)`, often gappy after `direct_sum`. The real rank may differ per edge and per stack element: fixed
shape, ranks that vary, which is the determinantal variety. In the tangent and optimization layer
the masks name the real slots: what lies in a coordinate's padded slots is not part of the tangent,
so a step stays within the real rank.

Variable ranks are what the layer is for in fitting. A good fit may want a small rank on one edge
and a large one on another; one rank everywhere either underfits or fits noise at extra cost. Rank
continuation starts low and grows ranks edge by edge ([`../rank_continuation.md`](../rank_continuation.md),
`examples/fit_varied_rank_tensor_newton_cg.py`). All of it needs an optimizer that holds the ranks
where they were put.

### The tempting simplification, and why it fails

No manifold operation requires minimal rank ([`numerical_contract_catalog.md`](numerical_contract_catalog.md),
checked against the dense oracle): `inner` and `norm` need an orthonormal, gauged frame;
`project`, `transport` and the gauge need orthonormality; `retract` is valid on a non-minimal frame.
So for a **given** tangent vector, inflating its ranks to the padded size (completing the frame
orthonormally, extending the coordinates by zeros) changes no result:

```
op(inflate(tangent)).to_dense()  ==  op(tangent).to_dense()
```

Why not drop the masks, then, and treat every padded slot as real? There would be no static
structure in the `jit` key at all.

Because optimization does not act on a fixed tangent: it computes a new one, the gradient, at every
step. At a rank-deficient frame the projected gradient generally has content in the padded
(completion) directions, and moving along them raises the rank. The masks say that content is not
part of the tangent. Without them every edge grows toward the padded size, and the rank control that
variable-rank fitting depends on is gone. The maskless equivalence holds, but only for operations on
a fixed tangent: the masks are a rank constraint, not bookkeeping.

### What keeping them costs, and how it is paid

Masks are static structure, carried in jax `aux_data` and so in the `jit` cache key. Rebuilt at
every optimization step, they would risk a recompile at every step. Two choices remove that cost:

- **SVD-based orthogonalization** puts the real content in the leading slots, so the masks come out
  the same prefix at every step at a fixed rank
  ([`uniform_svd_prefix_orthogonalization.md`](uniform_svd_prefix_orthogonalization.md)).
- **Value-hashed mask holders** key the cache on the mask contents, so a rebuilt but identical
  holder is a cache hit ([`uniform_pytree_composition.md`](uniform_pytree_composition.md)).

Together: no recompile within a fixed-rank stage, and one when the ranks change, as at a
rank-continuation step.

## Why boolean masks, not integer ranks

The rank structure has to be stored: a padded core cannot tell its own rank, since a real slot may
be numerically zero and a padded slot may hold junk. The question is the format.

- **Boolean edge masks** (the choice): for each edge, a 0/1 vector over the padded size marking the
  real slots; equivalently, a diagonal projector onto the real subspace.
- **Integer ranks**: the counts (`tucker_ranks`, `tt_ranks`), with a prefix mask `arange(pad) < k`
  rebuilt when needed. This assumes the real block is always the prefix `[0, k)`.

The two agree only while every mask is a prefix, and the operations T3 algebra is made of do not
keep it so: `direct_sum` concatenates masks, and a weights' `kronecker` takes their Kronecker product, and
both leave gaps (the examples are in the user page). Boolean masks are closed under these
operations with no data movement. Integer ranks are not: restoring the prefix after each `direct_sum` means
gathering each stack element's data to the top-left, a different movement per element, which is the
irregularity the uniform layout exists to avoid. Carrying the positions instead would reinvent the
mask. In that sense the mask is the smallest state the operations preserve, while the integer rank
is the smallest per object.

| Representation | Closed under `direct_sum`, `kronecker` | Same shape across the stack | Host-static | Notes |
|---|---|---|---|---|
| **boolean mask array** (chosen) | yes: concatenation, Kronecker | yes: the padded size | yes | used directly in the masking products; rank is `mask.sum(-1)` |
| integer rank counts | no: a count cannot denote a gap | yes | yes | reads directly as the stratum of the variety, and is trivially canonical; but every `direct_sum` needs a per-element compaction |
| lists of real positions | yes | no: lengths differ per element | yes | a sparse mask; ragged across the stack, so it would be padded and masked again |
| tuples of bools | yes | yes | yes | hashable, but boxed: materialized for every product, slower eager and larger stacked; a bool array hashes by its bytes just as well |
| float mask doubling as edge weights | n/a | n/a | no | mixes structure (static aux, not differentiated, defines the rank) with a parameter (traced leaf, differentiated, scales the contraction); autodiff would differentiate the "mask" and a gradient step would corrupt it. Weights are a separate object ([`weighted_internals.md`](weighted_internals.md)) |

The one advantage of the integer and tuple forms, hashing by value for `jit` cache hits, can be had
on the boolean mask by hashing its bytes. A rank count alone would not be a sufficient key: two
gappy masks with equal counts but different positions are different computations.

What the choice costs:

- The rank is implicit (`mask.sum(-1)`), so it reads less directly than an integer field.
- A mask can hold a non-canonical or meaningless pattern that `validate` cannot cheaply vet; like
  minimal rank, `validate` does not check it.
- Masks do not prevent rank growth under arithmetic: `direct_sum` adds ranks, as on the ragged layer.

## Host numpy

The masks are host numpy arrays because their values are read on the host under `jit`:
[`uniform_pytree_composition.md`](uniform_pytree_composition.md#why-the-masks-are-host-numpy).
