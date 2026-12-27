# Uniform polymorphism: one kernel, two layers

For someone adding a uniform version of an operation, or an operation that should serve both layers,
and deciding where its code goes. The names follow [`../naming_conventions.md`](../naming_conventions.md)
§Polymorphism.

## The goal

On the real entries, the uniform layer computes what the ragged layer computes
([`../uniform_equivalence_contract.md`](../uniform_equivalence_contract.md)). The mathematics of an
operation is the same in both; what the uniform layer adds is the masks. So the aim is to write the
mathematics once, where the two layers cannot drift apart, and keep the masks in code that only the
uniform layer runs.

## When an operation gets a uniform version

When the uniform layer does it in a different and better way: faster, vectorized over the modes or the stack, or inside a jitted
function. The uniform layer need not have everything the ragged one has. Where a uniform version would convert to ragged, call the
ragged operation and convert back, it is left out, and the user writes those conversions (the maintainer, 2026-12-22).

## How the code divides the work

| Piece | Named | What it does | Examples |
|---|---|---|---|
| shared kernel | the ragged name (`tt_`, `t3_`, `fv_`) | the mathematics, mask-free; reads the layout off its operand | the `tt_*` chain ops (zippers, `tt_squash_tails`, `tt_left_orthogonalize`), `t3_absorb_tucker_into_tt`, `fv_conversions.t3_orthogonal_representations` |
| uniform twin | `ut3_`, `utv_`, `ufv_` | takes supercores, with `shape` and masks where it uses them: masks the input, calls the kernel, builds the output masks | `ut3_orthogonal_representations`, `ut3svd` |
| sampling twins | `t3_probe` / `ut3_probe`, … | each checks its layout and makes one call to the engine, which serves both | `ut3_sampling`, `utv_sampling` |

`ufv_conversions.ut3_orthogonal_representations` shows the pattern in a dozen lines: it masks the
supercores, calls the polymorphic `fv_conversions.t3_orthogonal_representations` on them, and builds
the frame masks from the ranks.

**What the code does today.** An operation that neither reads masks nor produces them has no twin:
one function under the ragged name serves both layers (which is why `utt_` is reserved and empty,
[`naming_rules.md`](naming_rules.md)). An operation that does has a uniform twin, with the mask-free
mathematics underneath shared where it can be. Where the uniform path needs something the ragged one
has no use for, the shared kernel takes it as an optional uniform-only argument
(`uniform_masks=` on `t3_orthogonal_representations`, `pad_masks=` on `tt_left_orthogonalize`)
rather than splitting into two copies. The sampling layer is built the other way, as typed twins.
Which of the two a new operation should follow is the maintainer's call when it is not clear from
its neighbours.

The sampling twins refuse the other layout with a `TypeError` that names the twin
(the notes of `packing._notes`, added to each twin's parse), so a user who calls the wrong one learns the right name.

## Inside a shared kernel: scans and maps

- **A scan over cores** (state carried along the train, as in a sweep) is one body run by `xscan`.
  `supercore[i]` and `cores[i]` both read as "core `i`", so the body is shared as it stands.
- **A map over cores** (independent work per core) has two forms. On the uniform side it can be one
  contraction over the leading `d` axis, against a loop on the ragged side
  (`t3_linalg.t3_precompute_inner_product_sweep`: `contract('dCzn,dCun->dCzu', ...)`): vectorized,
  the speed the uniform layer is for. Or it can go through `xmap`, a sequential `lax.scan` under jax,
  as the sampling engine's site rows do: one core's intermediates at a time, which bounds memory when
  they grow with the number of samples.

## The mask-once mechanism, and why it works

Mask the inputs once, then run the algorithm mask-free. The sampling engine takes every slot as real; its caller
masks the inputs, and what comes out in the shape of cores (`fit_variables`; the frontend's sampling methods). So one
engine serves both layouts.

It works for two reasons. The supercore's leading axis is the core index
([`../uniform_supercore_layout.md`](../uniform_supercore_layout.md)), so per-core code reads
`supercore[i]` as it reads `cores[i]`. And zeroed padding is inert in a contraction
(`0 × junk = 0`, for finite junk), so the real part of the result matches the ragged one. Where a
step writes junk back into the padding (an SVD, chiefly), the output is masked again
([`uniform_internals.md`](uniform_internals.md#the-masking-schedule)). How each operation is tested:
[`testing_strategy.md`](testing_strategy.md).

The sampling **vectors** follow the same boundary idea: they are packed once, at the boundary
(`backend.sampling.packing`: `pack_vectors` / `unpack_vectors`), not inside the operation. A
sampling operation takes uniform cores with packed vectors and ragged cores with ragged vectors; a
mismatch is a structural error, not a silent pack.

## A read-out that orthogonalizes first

`ut3_norm` and `ut3_inner` orthogonalize with the shared kernels, every slot taken as real, then read the norm off the
last core. Differentiating through that path gives nan, because the SVD's derivative divides by
differences of singular values and a masked train has several exact zeros; so their jax derivative
is a custom rule that keeps the SVD out of it (the comment block in `ut3_linalg.py`). A new read-out
built the same way meets the same problem.

## Dispatch

Where a function serves both layers, the layout is read off the operand, as numpy-or-jax is, and there is
no flag. Its arguments are annotated `RaggedOrUniform`, and its parse returns the layout as `s['form']`,
`'ragged'` or `'uniform'` ([Type patterns](../type_patterns.md), section 7). A function that does not parse
asks `is_ndarray` of the operand: true for one stacked supercore, false for a tuple of cores.
