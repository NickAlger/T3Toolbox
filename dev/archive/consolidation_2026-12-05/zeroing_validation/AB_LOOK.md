# Padding fixes A/B: the look (2026-12-05)

Step 1 of the A/B fix (survey `LIBRARY_SURVEY.md` R1, R2, J1, J3, J4, J5). No library edits yet. Prototype patch and
measurements on a copy of HEAD: scratch `padding_ab/` (`measure.py`, `compare.py`, `rows.py`; `head/`, `patched/`).

## The changes (existing chokepoints only, no `where`, no new helpers)

| Item | File, line | Change |
|---|---|---|
| R1 `UT3Variations.sum_stack` | `backend/ufv_operations.py:219` (`ufv_variations_sum_stack`) | 1 line before the sums: `tkv, ttv = ufv_masking.ufv_apply_variations_masks(data)` |
| R2 `ut3svd_supercores` | `backend/ut3_svd.py:324` (+ a docstring sentence) | Docstring only: `tt_supercore` "(assumed masked)", like the Tucker one |
| J1/J3 `+`, `-`, `sum_stack` (and J4 `squash_tails`) | `backend/ut3_operations.py:83` (`ut3_squash_tails`) | `_, tt = ut3_apply_masks(data)` -> `tk, tt = ...` (+ the comment) |
| J5 left/right orthogonalize | `backend/ut3_orthogonalization.py:240,245,253,260` | `_, mtt` -> `mtk, mtt`; `return data[0], ...` -> `return mtk, ...` |

R2: the docstring is right, not code. Without `content=` the function is never given the input's rank masks (only
the truncation masks), so it cannot know which slots are padding; it is a raw primitive and already states the
precondition for the Tucker supercore. Its only callers (`ut3svd`, `_reduce_left_to_right`) mask both supercores
with `ut3_apply_masks` on entry. The private `_ut3svd_shared_supercores` (`:478`) has the same unannotated line.

## Numbers

Measured HEAD vs patched copy: clean inputs give bitwise the same outputs for every item, numpy and jax, and
`newton_cg` on `UNIFORM_MANIFOLD` (4 Newton steps, numpy and jax) is bitwise the same; `norm()` (which goes through
`ut3_left_orthogonalize_tt_cores`) bitwise the same. Finite junk in: every item's whole output is now bitwise the
clean call's (before: R1 real slots off by 2.1e3 at scale 7.8; the rest junk in the Tucker padding). R2 unchanged
by design (the precondition is stated, not removed).

## Cost

J1/J3/J4/J5: none in numpy; the masked Tucker supercore is already computed by the existing `ut3_apply_masks` call
and was discarded (under jit one small `d*n*N` multiply is no longer dead code). R1: one multiply over the input
variations, about the cost of the sum itself; there are no internal callers. R2: none.

## Side effects to accept

- The one-place squash fix also zeroes `UniformTuckerTensorTrain.squash_tails()`'s Tucker padding (J4, a "lean"
  row). Keeping J4 out would mean masking in the three frontend methods instead (3 lines, one extra multiply each).
- R1 masks unconditionally (mask on entry, like the rest of the layer), so a same-mask `K` stack's sum also comes out
  with zero padding (a "borderline" row). Masking only when the masks vary over the summed axes would keep that
  case as it is, at about 3 more lines of host `np`.

## Tests

- J1/J3/J4/J5: one test in `tests/test_uniform_tucker_tensor_train.py`, class `TestUniformGarbageAndDegenerate`
  (its `_corrupt` helper exists): corrupted inputs give bitwise the clean result, subTests over `+`, `-`,
  `sum_stack`, `squash_tails`, left/right orthogonalize. Also one line each in `tests/test_junk_coverage.py`'s
  `FRONTEND` (`case(lambda e: (e.ux + e.ux).data[:2], cores=F)`, likewise `-`, left/right orthogonalize):
  checked to fail at HEAD and pass patched. The env's point is unstacked, so a `sum_stack` row there is degenerate.
- R1: one test in `tests/test_uniform_frame_variations_format.py` next to `test_sum_stack_matches_ragged`: a frame
  stack with varying ranks, junk-padded variations, the sum bitwise the clean one. That file currently has another
  agent's uncommitted edits: add the test after they land.
- R2: no test can fail today (a docstring change). The callers' guarantee is covered indirectly by `test_junk_coverage`'s
  `LocalModel.retract` and `newton_cg` rows (the uniform retraction is `ut3svd`) and by the grouped
  `test_sharing.test_grouped_ut3svd_garbage_robust`; I found no direct junk test of the unshared `ut3svd`.

## Done (2026-12-05, branch `padding-ab`, uncommitted)

**Sizes.** Library: 4 files, +15/-8 lines (code: 1 line in `ufv_variations_sum_stack`, 1 in `ut3_squash_tails`,
2 + 2 in left/right orthogonalize; the rest comments and the `ut3svd_supercores` / `_ut3svd_shared_supercores`
docstring, "zero padding in" for both supercores). Tests: +46 lines in 3 files (`test_new_tensors_come_out_with_zero_padding`
with 72 subtests; `test_sum_stack_over_varying_masks_ignores_garbage`; 4 `FRONTEND` rows in `test_junk_coverage.py`).
All new tests and rows fail on the branch's HEAD library and pass after.

**Measurements** (`measure.py`/`compare.py`, HEAD against the working tree). Clean padding in: every output bitwise
the same, numpy and jax; `newton_cg` on `UNIFORM_MANIFOLD` (4 steps, numpy and jax) and `norm()` bitwise the same.
Finite junk in: every fixed item's whole output now bitwise equal to the clean call's (before: R1 real slots off by
2.1e3 at scale 7.8; J1/J3/J4/J5 the inputs' junk in the Tucker padding). R2 unchanged by design (stated precondition).

**Gate.** Doctests of the 4 changed modules (5) and of `uniform_tucker_tensor_train` / `uniform_frame_variations_format`
(25): pass. Changed test files alone: 62 / 82 / 7 passed (473 / 67 / 119 subtests). Full suite (`-v -n 2`):
2,097 passed, 7 skipped, 1 xfailed, 96,330 subtests (before: 2,095 / 96,254; the difference is the 2 new tests and
72 + 4 new subtests). Slow tier, serial, both files: 52 passed, 13,076 subtests (26.5 min). Floor env (`tttt`):
the 3 changed test files pass (62 / 82 / 7).

**Release-notes sentence.** Uniform `UT3Variations.sum_stack` no longer lets one stack element's padding leak into
the sum when the stack's ranks vary, and uniform `+`, `-`, `sum_stack`, `squash_tails` and
`left/right_orthogonalize_tt_cores` now return zero padding in the Tucker supercore instead of carrying the inputs'.
