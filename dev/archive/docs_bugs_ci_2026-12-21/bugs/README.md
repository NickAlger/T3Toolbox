# U4. The bug list: re-run, then fix what still happens

**Purpose.** One scripted re-run of every recorded finding (the how-do-I list, the bug section of the old roadmap,
the later sections), so that what is already fixed is marked and what remains is known; then the remaining small
defects fixed one at a time. A defect whose fix needs a ruling of a design unit is listed in that unit (table at the
end).

**Kind of session.** Independent work through a list; a few items need a one-line ruling. **Size:** medium.
**Depends on:** nothing.

About a third of the recorded findings were found fixed or moot on 2026-12-20 (mostly by the redesign of frames and
tangents and by the matcher arc): A, B, 2, 3, 5, 6, 7, 12, 14, 27, 29, 30, 31, 32, 37, 53, 57, 68, 70, 82-85, 92, 101,
105, 106, 109, 111, 116-118, 121, S10, S11, S13; the `zip` truncations; `tt_squash_tails` promoting float32; complex
cores giving a wrong norm (not reproduced). Most were re-run that day, not all: the re-run confirms.

## Items

Sources: `LF` = `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md` (numbers `#n` and `Sn` are its own); `08` =
`dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`; `M/` = `dev/archive/matcher_arc_2026-12-20/`; old HANDOFF =
`dev/archive/handoff_2026-12-20_pre-reorganisation.md`. Checked against the code of 2026-12-20.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | Re-run 08 §1 and LF end to end; mark what is fixed; then read 08 §5 (the backlog, whole in `carried_over.md`) line by line and send each line to the unit its area names. Unplaced so far: LF #67 (`compute_manifold_dim`, renamed, not traced) and LF #112 (the backend validates little; probably fixed by the matcher arc) | 08 §1, §5; LF | partly (about 75 findings ran) | I |
| 2 | `tree_map` / optax over a T3 and a gradient of other ranks silently returns a T3 when the shapes broadcast (LF #33) | LF | ran | F (or Doc) |
| 3 | `T3Tangent.from_vector` returns views of a numpy vector (LF #42) | LF | ran | F |
| 4 | `load('my_t3')` does not append `.npz`; the `.npz` records no class (LF #34, #35) | LF | ran | F |
| 5 | `safe(None, None)` is not unsafe mode; the first check raises `TypeError` (LF #94) | LF | ran | F |
| 6 | The uniform `rank_adjustment_sweep('left_to_right')` after a capped `t3svd` changes the tensor (relative 0.098); its orthogonality precondition is not checked, and whether safe mode should check it is the maintainer's call (LF #11) | LF; old HANDOFF "Behaviour" | ran | F + D |
| 7 | `(x - y).norm()` loses accuracy across gauges; `_tt_difference_norm` is private (`fv_operations.py:534`) | 08 §1b | read | F |
| 8 | `t3svd(assume_orthogonal=True)` is unchecked (LF #32). The complex-cores half of that note is not reproduced | `M/FOR_THE_REFACTOR.md`; 08 190-192 | complex: ran; rest no | F/D |
| 9 | A float32 SVD in a padded-frame test once failed to converge under test mode; the parser sometimes adds a "fit exchanged" hint where it is beside the point | the matcher arc's report, "Noticed" | no | I |
| 10 | Masks are always boolean now, so the dtype in `ValueHashedMasks`' key is redundant (`common.py:645`) | `M/STATUS.md`; old HANDOFF | read | R |
| 11 | Search for iterative functions that stop on a tolerance and take a stack. The maintainer's principle (2026-12-20): "for now I do not think stacking should be supported inside any iterative method which ends based on a numerical tolerance" | `M/OPEN_QUESTION_extension_surface.md`, "Also offered" | not done | I |
| 12 | `t3svd_dense` on a stacked array reads the stack axes as modes (LF #41) | LF | not cleanly | D/Doc |
| 13 | `segment(1, 10)` clamps silently (LF #107) | LF | ran | D/F |
| 14 | `X * x` with a dense `X` now returns the elementwise product through `__array__` (it used to be an object array): wanted? (LF #4) | LF; 08 §1 | ran | D (one line) |
| 15 | `ut3_conversions.py:76`, `t3_to_ut3`: when `N` is too small the message names `t3svd` as a way to cut it, which it cannot. The maintainer, 2026-12-07: not worth doing alone; fold into a later change there | old HANDOFF "Small cleanups" | read | F |
| 16 | The 2026.2 recon backlog (08 §5g item 51): re-verify each | 08 §5 | no | I |
| 17 | 09 A13's two arguable cases (items 103 and 115 in an older numbering; in `carried_over.md`) | 09 A13 | no | I |

**In design units instead:** S1 (U15, shared factors); S2, #38, #64, #80, #58, and `MANIFOLD.base_point` on a rank-0
uniform T3 (U14, degenerate chains); #24 (U5, contractions); S19 (done in U1: `inner` takes the frame); S8, S9 (U12, optimizers); #22, #54, C, S7 (U13,
numerical checks); S3, #62, #63 (U17, readability); `stack_frame` on stacked frames (U2); #73, S5, S14 (U8, boundary
conventions); #50 (U10, performance options); the gaps and conveniences (U18).

## Records not to plan from

- The order "bug fixes after Part 1, then the matcher arc, then Part 2" (old HANDOFF; 08 §0; the top of LF): the matcher
  arc ran first, and most of the "promoted set" was fixed in passing.
- Bug 8 (uniform `+` squashes), 105 (`from_t3` squashes), 29 (`COREWISE.retract` on a manifold tangent: now refused by
  type), and the gauge scout's mismatches: no longer so (ran).
- LF was written before the redesign: where it says "variations", `uniform_manifold`, `shared_geometry`, "carriers" or
  `project` on a geometry, read it through `dev/archive/refactor_notes_2026-12-20/names_after_the_redesign.md`.

## Read first

`dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`; `carried_over.md` (08 §1, 09 A13, the open sections of LF,
the whole backlog of 08 §5); `docs/contributor/numerical_contract_catalog.md`.

## Questions for the maintainer

1. `X * x` with a dense `X` (item 14).
2. Should safe mode check the orthogonality precondition of `rank_adjustment_sweep` (item 6)?
