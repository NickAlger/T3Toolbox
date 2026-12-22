# Uniform layer internals

For someone changing how a uniform operation masks, sweeps or holds its masks, who wants to know
what the design rests on. How uniform operations are tested (against ragged, with exact output masks
and junk-padded inputs) is [`testing_strategy.md`](testing_strategy.md); where code goes between the
layers is [`uniform_polymorphism.md`](uniform_polymorphism.md).

## The masking schedule

When to mask: once up front, or again along the way? The equivalence contract
([`../uniform_equivalence_contract.md`](../uniform_equivalence_contract.md)) prescribes a result,
not a schedule. Any schedule is correct whose real entries match ragged and whose output masks are
exact ([`testing_strategy.md`](testing_strategy.md)), so a schedule needs no proof of its own. The
code uses the simplest one that meets the contract:

- **mask on entry**, so that junk in the padding cannot reach a real entry through a contraction;
- **mask again after a step that writes into the padding**, chiefly an SVD, which fills the padded
  columns with arbitrary orthonormal completions.

Between those points the data stays where it is. Arithmetic does no compaction
([`../uniform_masks_vs_ranks.md`](../uniform_masks_vs_ranks.md)); the one compaction is the aligned
frame's `ufv_compact_frame` ([`augmented_frame_internals.md`](augmented_frame_internals.md)).

## Ranks that are not minimal

Orthogonalizing a core whose rank is not minimal can lower the realized rank: an `n×N` Tucker core
with `n > N` has only `N` nonzero singular values. The uniform sweeps' rank recurrences
(`_left_orthogonalized_tt_ranks` and its siblings in `ut3_orthogonalization.py`) compute the same
ranks as the ragged path, and `pad_safe_svd` keeps the completion at the zero singular values on the
real slots ([`uniform_svd_prefix_orthogonalization.md`](uniform_svd_prefix_orthogonalization.md#the-completion-at-zero-singular-values)).

## Why the core index leads

A uniform supercore is laid out `(d,) + stack_shape + per-core axes`, with the core index first and
the stack after it, while ragged cores are stack-leading. Two things follow.

- **Shared code reads both layouts.** A function that takes a ragged tuple or a uniform supercore
  (the TT orthogonalization sweeps, the zippers) relies on `supercore[i]` and `cores[i]` both being
  core `i`. The price is that such a function cannot assume the stack leads: in the uniform case the
  stack axes start at axis 1.
- **The sweeps scan without moving data.** `lax.scan` scans axis 0 only. Laid out stack-leading,
  `stack_shape + (d,) + ...`, the uniform objects would read more like the rest of the library, but
  every sweep would need a `moveaxis` of `d` to the front on every pass, or give up scanning. The
  sweeps are central and the uniform layer exists for speed under `jit`, so `d` leads.

The user-facing account is [`../uniform_supercore_layout.md`](../uniform_supercore_layout.md).

## The masks in the optimizers

The uniform optimizers hold the masks as loop-invariant state: `UniformManifoldGeometryOps` keeps
`shape`, `masks` and `coordinate_masks` as value-hashed fields, and only the supercores are traced. The
masks change only when the ranks do, which is when a recompile is right.

Holding them fixed assumes the retraction keeps the ranks. From a point whose ranks are not minimal
it would truncate to the realizable rank and no longer match the held masks, so
`UniformManifoldGeometryOps.from_point` requires a minimal-rank point (reduce it first with
`uniform_minimal`); a local model that never retracts builds its geometry with `from_frame`, which
does not check. The same recipe for a user on raw `.data`:
[`../uniform_backend_jit_recipe.md`](../uniform_backend_jit_recipe.md).
