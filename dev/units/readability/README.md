# U17. Rewrites toward the mathematics

**Purpose.** Rewrites with no change of behaviour that bring the code closer to the mathematical statement: the
remaining candidates of the simplification arc (opened 2026-12-08) that are about how code reads. The maintainer asked
to see two or three before more are done (simplification question 7: T10, T11, T7 were proposed as the first).

The aim, in his words (2026-12-08): "Something following a clean mathematical spec is the most simple, and deviations
from it or exceptions to it are the complexity." Fewer features, options, names or lines are not simplifications in
themselves; "nothing calls it" is not a reason to cut; private helpers count as much as the public interface. His
rulings of that arc, which bear on every unit, are in `carried_over.md`.

**Kind of session.** A short planning session (sketches shown), then independent work through the list. **Size:**
large, as a list. **Depends on:** nothing (U1, for the augmented frames of item 1, is done).

## Items

Sources: `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md` (its live parts are in `carried_over.md`); `S2/` =
`dev/archive/simplification_surveys_2026-12-08/survey2/`; `LF` = `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`;
`08` = `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`. Every sketch in the surveys was checked against the code of
2026-12-08; several functions have changed since, and the check scripts use old names: re-read a sketch against the code
before building it.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | T9: padded and aligned frames: a pass as loops in the math note's order; six duplicate helpers; one schedule for both layers. Recount after the 2026-12-20 rebuild of the augmented start | SR T9; `S2/R5_augmented_frames.md` | no | B |
| 2 | `ufv_augmented_centers` takes two arguments that must be `None` together (`uniform_augmented_frames.py:306`); the maintainer's idea of a helper for new centers from old centers and the new frame | SR "What the redesign left" | read | D then B |
| 3 | With `alternate=False` the alignment can stop right after the truncating pass, which the docs say never happens (LF S3) | LF | not re-read after 2026-12-20 | F/Doc |
| 4 | The uniform aligned frame compacts to the grown point's widths; the `level_widths` order comment (LF #62, #63) | LF | no | Doc |
| 5 | T10, S28: the uniform T3-SVD written once, pad-safe always, one rank recurrence; two complete T3-SVD algorithms (interlaced; two-phase with sharing). The sketch `S2/checks_r7/sketch_ut3svd.py` needs porting. With it, the `out_mask` code that only cleans output padding (from U7): check each use first | SR | no | B / D |
| 6 | T11: ragged algebra: one inner-product sweep; `tv_to_t3` as the general block core; named steps in the truncating Hadamard product (`S2/r6_check*.py` need porting) | SR T11 | no | B |
| 7 | T16, S17: the dense reference readable in place and independent of the library: `reference/sampling_definitions.py` imports `probing`, `apply`, `entries` (lines 166-168, 772-807) | SR T16; LF S17 | read | B |
| 8 | **Looked at 2026-12-22.** The library has one such place, the message on the 2026.4.0 form of `update=`; docstrings that pointed at old releases are reworded. The old vocabulary of `tests/_fits.py` states fits briefly and is kept. T19: compatibility code in the library and in the tests' translation layer (backward compatibility is not a consideration now: "Do not worry about breaking old releases. The next release breaks almost everything already", the maintainer, 2026-12-20) | SR T19 | grep, not read | I then remove |
| 9 | **DONE 2026-12-22**, with `_require_ragged`, `LocalModel._tangent`, 27 unused imports and the message on the 2026.4.0 form of `update=`. Also `fitting._tangent_at`, which only `_tangent` called. T20 (rest), LF #18: `items_are_uniform` (`common.py:487`, no caller); a commented-out `t3_sum_stack` (`t3_operations.py:268`). `_grouped_einsum` is U5's | SR T20 | grep | remove |
| 10 | **DONE 2026-12-22.** The stacking helpers keep an `n_supercores` argument that is always 4 (`ufv_operations.py` 120, 140) | SR | read | B |
| 11 | S22: about forty one-line members on frames and tangents that mirror another member; not re-audited since the redesign | SR S22 | no | I |
| 12 | The packing arc's rulings upstream of sampling (the maintainer, 2026-11-24): `tt_left/right_orthogonalize` return both results; the pad-safe sweep as its own uniform function; `t3_orthogonal_representations` and `fv_to_t3` ragged only; masks required on two uniform orthogonalizations; no `use_jax` on rank functions; recursive tree types on `ut3_to_t3`. Re-verify each | 08 §5a item 2 | not re-checked one by one | re-verify |
| 13 | T14, the rest: the per-block decomposition once; the dual jet in one place (U1 moved ⟨y, M y⟩ into the engine; the rest is open) | SR T14 | — | B |
| 14 | **Looked at 2026-12-22.** `_require_ragged` has no caller left. The other two stay: the language cannot tell `F` from `(d,)+F`, nor write "a number, or `m` of them". Hand checks the type language already states, left from before the matcher (U1 inventory, 2026-12-20): `_require_ragged`'s refusal of one packed array where the signature says `Sequence` (the parser refuses it: tested); `derivative_block_weight_to_taylor`'s `D` of at most one axis (a shape with `\|`); `_read_lengths` (a `Union` of a number and `len='m'`). Small deletions; or by whoever next touches the module | U1 planning, 2026-12-20 | ran (one case), read | R |
| 15 | **DONE 2026-12-22: one home, `packing._is_packed_vectors`.** The backend recognises the frontend's `PackedVectors` by its class name, for messages only (`jets._is_packed_vectors` and about ten sites in `packing`, `data_preparation`, `sampling_variables`, `fitting`); one home, or none now that the parser names what it got | U1 planning, 2026-12-20 | grep 2026-12-21 | D then B |
| 16 | T12: `contractions.py` laid out to mirror its specification (the language and the exact group-size solver kept: the maintainer, firm); `jet_contract` as two named parts; the dispatch idiom. Since 2026-12-24 three operands are always two pairwise contractions (`contract(first=)`), and `_grouped_einsum` is gone | U5, item 2 (`dev/archive/performance_2026-12-25/unit_pages/U5_contractions_README.md`); SR T12 | no | B |
| 17 | An internals section for `jet_contract` in `docs/contributor/contractions_internals.md` (its section 6 now covers the order of contraction; the rest is not written) | U5, item 7 | read | Doc |

**Withdrawn, and not to be revived** (the simplification arc): replacing `contract`'s solver; forcing boundary ranks to
1; a plain SVD in the uniform T3-SVD; one direction and one adjoint per engine call; fewer options on `newton_cg` and the
alignment; dropping `continuation_ranks`; a smaller tensor class, a smaller uniform frontend, fewer named entries; "public
leftovers" and a smaller stacking module argued from usage.

## Records not to plan from

- Every line number and many names in the simplification surveys (`survey/`, `survey2/`): they predate the redesign and
  the matcher arc; evidence only. Disregard arguments from usage counts or size in the first round.
- The older "simplification pass" of `08_ROADMAP.md` §6 is not this; its scope was never set.

## Read first

`S2/BRIEF_ROUND2.md` ("What simple means", the structure that must be preserved); `carried_over.md` (the rulings, the
withdrawn list, how far to trust the surveys); `dev/archive/simplification_surveys_2026-12-08/briefing.html`.

## Questions for the maintainer that belong here

1. Do the rewrites match what he wants? Two or three shown first (T10, T11, T7 were proposed).
2. S11, S22, S28: carry forward or drop (simplification question 9; S11's cases are in U12 and in U13, archived).
