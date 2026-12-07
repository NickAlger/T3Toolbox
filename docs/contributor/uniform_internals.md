# Uniform layer — implementation internals

Contributor-facing design records for the uniform layer that user docs reference but do not carry.
How uniform ops are tested (against ragged, plus exact output masks and garbage-padded inputs) is
[`testing_strategy.md`](testing_strategy.md).

## The equivalence contract resolves the masking schedule

A recurring stuck-point was "apply masks once up front, or re-mask along the way?" The contract
dissolves it: **it prescribes a result, not a schedule.** Any masking schedule whose real parts
match ragged, and whose output masks are exact ([`testing_strategy.md`](testing_strategy.md)), is
correct; there is no need to prove the schedule correct a priori. The schedule adopted, as the
simplest that satisfies the contract:

- **mask on entry** — zero the garbage so it cannot flow into a real result through a contraction;
- **re-mask after any step that writes garbage back into the padding** — chiefly an SVD, whose
  padded columns get filled with arbitrary orthonormal completions.

Between those points the data stays put (arithmetic does no compaction —
[`../uniform_masks_vs_ranks.md`](../uniform_masks_vs_ranks.md); the aligned frame's `ufv_compact_frame`
is the one compaction, [`padded_frame_internals.md`](padded_frame_internals.md)).

## The not-minimal-ranks case

Orthogonalizing a non-minimal core can change the realized rank (an `n×N` Tucker core with `n>N` has
only `N` nonzero singular values). The uniform sweeps' rank recurrences
(`_left_orthogonalized_tt_ranks` and friends) mirror the ragged ranks, and `pad_safe_svd` completes at
the zero-σ slots ([`uniform_svd_prefix_orthogonalization.md`](uniform_svd_prefix_orthogonalization.md)).

## Supercore layout: the polymorphic straddle, and the rejected alternative

**The polymorphic backends straddle the two layouts.** Functions meant to accept both a ragged
tuple and a uniform supercore (e.g. the shared TT-orthogonalization sweeps) rely on
`supercore[ii]` and `cores[ii]` both yielding "core `ii`." That works precisely *because* `d`
leads in the uniform case — but it means the two input shapes differ by the inserted leading axis,
and a polymorphic function cannot assume stack-leading.

**The alternative we rejected:** lay uniform objects out stack-leading,
`stack_shape + (d,) + (per-core axes)`, to match the rest of the library. This reads more
consistently, but `lax.scan` only scans axis 0, so every sweep would either `moveaxis` `d` to the
front (data movement, on every pass) or forgo scanning. Since sweeps are central and the uniform
layer exists for GPU/JIT efficiency, paying a `moveaxis` per sweep defeats the purpose. The
consistency win was not worth the performance and compilation cost.

## Masks as loop-invariant state in the optimizers

The masks are loop-invariant state, held on the uniform geometry as value-hashed fields. They change
only when the ranks change, where a recompile is right. The user recipe is
[`../uniform_backend_jit_recipe.md`](../uniform_backend_jit_recipe.md).
