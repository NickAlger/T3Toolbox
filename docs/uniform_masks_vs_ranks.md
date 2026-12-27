# How the rank masks behave

> Every `UniformTuckerTensorTrain` and uniform frame tracks the *real* extent of each
> padded edge with a **boolean mask**. This page is how to read and work with those masks: what a
> mask means, how it changes under arithmetic (it can go non-prefix — that is normal), what the
> masks do for you during optimization, and the one structural precondition they add. The decision
> record behind the representation — why boolean masks rather than integer ranks, and the
> alternatives that were rejected — is
> [`contributor/uniform_rank_masks_rationale.md`](contributor/uniform_rank_masks_rationale.md).

## What a mask means

A padded core cannot tell you its rank by itself: a "real" slot may be numerically zero, and a
padded slot may carry junk. The mask is the stored answer — for each edge, a 0/1 vector over the
padded size marking which slots are real; equivalently, a diagonal **projector** onto the real
subspace. The integer rank is *derived*: `mask.sum(-1)`. The two views cooperate: the integer
**names** the stratum of the determinantal variety your object lives in
(`docs/uniform_ranks_and_varieties.md`); the mask **tracks which coordinates realize that stratum**
through a computation.

## What the masks do for you in optimization

The masks are not bookkeeping — they are a **functional rank constraint**. In the tangent /
optimization layer the masks zero the coordinates in the padded slots, so **a gradient step cannot
put content beyond the real rank**: at a rank-deficient frame the projected gradient generally has
components in the padded ("completion") directions, and without the masks every edge would grow
toward the common padded rank — losing rank control and overfitting. Variable ranks are the point:
a good fit may need a small rank on one edge and a large one on another, and *rank continuation*
(`docs/rank_continuation.md`) grows ranks edge-by-edge on exactly this machinery.

The compile-time consequence is equally observable: masks are static structure (jax `aux_data`),
and the library arranges — SVD-prefix orthogonalization plus value-hashed mask holders — that
**nothing recompiles within a fixed-rank stage; a recompile happens exactly when the ranks
genuinely change** (e.g. a rank-continuation step), which is correct and rare.

Note what masks are **not**: a compression. `n` and `r` still grow under `direct_sum`/`×` exactly as ragged
ranks do, so the padded supercore grows and jit may retrace; the mask only keeps the bookkeeping
clean during that growth.

## Masks change under arithmetic — and can go non-prefix

T3 **tensor** algebra is built from two primitives on the underlying core spaces: addition is a
direct sum (cores block-concatenate; ranks add) and multiplication is a Kronecker product (ranks
multiply). The masks transform the same way — under `direct_sum` they **concatenate**, under `×` they
**Kronecker** (on the uniform layer `×` exists only as a weights' `kronecker`; there is no uniform
T3×T3 product) — and these produce real-slot patterns that are **not intervals**, even from interval
inputs:

- *Multiply.* `x` real in `{0,1}` of `n_x=3`, `y` real in `{0}` of `n_y=2`. The product's real set
  in the flattened Kronecker index `i·n_y + j` is `{0·2+0, 1·2+0} = {0, 2}` — strided, with a gap.
- *Add.* Concatenating a prefix-with-slack `[0, k_x) ⊂ [0, n_x)` to another block leaves a gap on
  `[k_x, n_x)` before the second block — not a prefix.

So after `direct_sum` (or a weights' `kronecker`) the `.masks` may be **gappy**. This is expected
and correct — the data stays in place (no compaction), and a gappy mask works fine for what
most operations do with it (masking-to-zero inside contractions, where any pattern works).

## Canonical form vs working form

The **prefix** mask is the *canonical form*; the general (possibly gappy) mask is the *working
form*. Exactly one operation needs the canonical form — SVD truncation keeps top-`k` singular
values, which come out in prefix order — and the T3-SVD *produces* it: `ut3svd` orthogonalizes,
runs fresh SVDs, and applies freshly built prefix masks to the Tucker edges and the interior bonds, ignoring whatever pattern the input had.
So **re-canonicalize with `ut3svd` whenever you want the prefix form**; between SVDs the
working form flows freely. The two boundary legs are the exception: they are shared with what stands beyond the chain,
so no sweep reorders them, and their masks stay the input's, gaps included
([boundary legs](boundary_legs.md#the-uniform-layer)).

The T3-SVD changes the masks and not the padded widths: the output has the input's `n` and `r`, however low the
new ranks are. `x.narrowed(n=, r=)` then drops trailing padding, and `x.widened(n=, r=)` adds some; both keep the
tensor, and `narrowed` raises rather than drop a real slot.

Two practical consequences:

- **Extracting a dense real sub-block through a gappy mask** (e.g. `ut3_to_t3`) is a
  gather/`argwhere`, not a slice — or re-canonicalize via `ut3svd` first.
- **The mode axes have no mask.** The real mode sizes are the static integers `shape`, which `direct_sum` does not
  change, so `to_dense` takes a *static* prefix-slice on the physical axes. Only the edge (rank) masks go gappy.

## Tangent masks: the frame's

Everything above is **tensor** algebra. A tangent vector or a covector at a frame (`UT3Tangent`,
`UT3Cotangent`) holds no masks of its own: its coordinates are bare supercores, read through the
**frame's** masks. Every vector at one frame, every member of a `K` stack included, has the same
real slots.

| op | real slots |
|---|---|
| `v + w`, `v - w`, `α · v`, `-v` | the frame's; the result is at the same frame |
| `v.sum_tangents()` (sum over `K`) | the frame's |

Nothing here concatenates or multiplies masks, so no new static structure arises: no fresh jit cache
key, no recompile. Two vectors combine only at **the same frame**: the same padded shapes, mode
sizes and masks (structural, checked in every mode, a cheap host-side comparison valid under jit),
and numerically equal real entries (checked in safe mode). In ragged a mismatch would show as a shape
error; in uniform the padding hides it, so the structural part of the same-frame guard is what
catches it.

## Masks are host numpy

The masks on any uniform object are **host numpy arrays** — always, even when the supercores are
jax. This is part of the API: backend users supply numpy masks (the signature tag is
`HOST bool, static` — see [`reading_signatures.md`](reading_signatures.md)), and under jit the
masks fold into the compiled program as constants at zero per-call cost. The full jit story:
[`uniform_backend_jit_recipe.md`](uniform_backend_jit_recipe.md);
why this is load-bearing: [`contributor/uniform_pytree_composition.md`](contributor/uniform_pytree_composition.md).

See also `docs/uniform_supercore_layout.md` (why the core index leads) and
`docs/uniform_ranks_and_varieties.md` (what a stacked uniform T3 represents).
