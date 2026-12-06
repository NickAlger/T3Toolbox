SIGN OFF

# K6 part A: build review, round 1

The reviewer of K6's build (Claude), 2026-12-04. I reviewed the working tree on `k6-wip` (7 files against `HEAD`), frozen
at 14:02 CT into `scratchpad/k6_build_reviewer/A/` (`k6/reviewer_tools/b_snap.sh`), and the handover
`K6_partA_HANDOVER.md`. I checked them against `K6_DESIGN_NOTE.md` rev 1 §7.1, `k6/prose_edits.md` §0 and §2, and
decisions 160 to 164. Plan: `k6/BUILD_REVIEWER_PLAN.md`. Tools: `k6/reviewer_tools/b_*` plus the inherited ones (the
plan's table).

**Verdict: SIGN OFF.** No blocking or should-fix finding. There are three minor findings; none needs a change in part A.
**Part A can be committed as it stands, and part T built on it.**

## 1. What I ran, and what it showed

| bar | check | result |
|---|---|---|
| the library is the design's | `diff -r` of `t3toolbox/` between the frozen tree and my own build of the designer's prototype (`proto_edit.py ROOT A` on `git archive HEAD`) | identical: every prototype-based check I made before the handover applies to the built library |
| (1) nothing that ran before changes | the whole suite on the frozen tree, `-n 2 -v`, with my witness plugin (`b_suite.sh`) | **2,055 passed, 7 skipped, 1 xfailed, 95,790 subtests**, exit 0 (44:25) |
| | tally by node and subtest label (`k3/.../r2_tally.py`), against `k5/partR_final_suite_v.log.gz` (the same library before A) | 2,039 SAME with the same labels; 22 NEW (§2); 2 MORE (`test_every_public_name_is_a_function_of_the_module` 7 → 14, `test_every_public_function_has_a_doctest` 14 → 18: they loop over `__all__`); 1 GONE: `test_the_public_names_are_these_seven`, which is the renamed `..._are_these`. No OUTCOME change, no FEWER, no CASES-DIFFER |
| | the same tally against the builder's `k6/partA_suite_v.log.gz` | 2,063 SAME: my run reproduces the builder's node for node and label for label |
| | `k6_today.py record` on A; `compare` against the base; `b_records.py old` | 359 arrays bitwise, 0 differ; every row of today's names and of the functions not renamed: 360 rows identical in verdict and whole words, 644 arrays bitwise |
| (2) each new function bitwise the one it replaces | `battery.py inprocess` on A; `save` on the base, then `compare` on A | 5,620 / 0 differ, none raised; 5,620 / 0 differ |
| | `b_extra.py`, inputs the battery lacks: `W = (0,)` and `(3, 0)`; orders `(0,)`, `(0, 0)`, `(1, 0, 2)`; `d = 1` of size 1; float16, complex128, int32; mixed precisions; six forms of the length; jax f32 eager and under `jit` (the frontend too); and `--x64` | 3,688 / 0 differ, 0 both-raise, in both modes. Every result shape is the one its docstring states |
| (3) the refusals | `k6/refusals.py` on A | 94 of 149, the same rows as on my prototype: every J row, F1/F2, S2 of the new functions, and the unchanged D1/C4 rows. The other 55 are part R's. Every fix in these rows runs to its end |
| (4) the tests can fail | my 28 mutants (`b_mutants.py`, written before the build) on the frozen tree | **28 of 28 KILLED**, each by a new test of part A (§3). B13, the dispatch mutant: see the note after the table |
| | the designer's set (`k6/mutants_A.py`) on a copy | 14 of 14 KILLED (M1 to M7, M2b, M12, M12b, M15, M16, M18, M19), the builder's record reproduced; the copy was restored bit for bit |
| (5) the texts, the style, the surface | the module doctests of `jets`, `data_preparation`, `fitting` | 41 passed |
| | `k5/.../r4_static.py` base vs A | exactly the 7 + 4 + 11 names added, nothing removed; one new edge `data_preparation → contractions`, no cycle; 4 `typ.Any`s added, all on the private readers' `value` (prose §5) |
| | the added lines | none longer than 120 columns; the signatures' three columns are aligned (I read them), and `length`'s long type sits on its own line with its comment below, as prose §1 says |
| floor | `tttt` (Python 3.9, numpy 1.22, jax 0.4.30), serially: the four touched test files, then the three modules' doctests (`b_floor.sh`) | `test_jets` 31 passed; `test_data_preparation` 40 passed; `test_import_graph` 10 passed; `test_dispatch` 114 passed, 1 skipped (34:44; the skip comes from one of the file's own guards on the jax version, `jax.monitoring` or `_cache_size`; K6's four new tests have no skip path); doctests: `jets` 19, `data_preparation` 15, `fitting` 7 passed. Logs: `scratchpad/k6_build_reviewer/floor/` |

B13 is my mutant that makes `probe_derivatives_to_taylor` always use numpy; its target is `test_dispatch` by `-k`.
It was KILLED by `TestDispatch::test_jit_the_kind_first_preparation_functions` (4 subtests). My other 28 mutants were
killed by the new tests of `test_jets` and `test_data_preparation`, each by name, as follows:
- the converters' four arithmetic mutants by the four oracles of `TestTheKindFirstConverters`;
- B05, the dtype mutant, by `test_the_dtype_is_kept_...`;
- the J2, J3 and J4 rows (container and words) by `test_the_refusals` and the module table;
- the S2 rows (count and words) by `test_the_counts_...` and the table;
- the norms by `test_the_block_norms_...`, including B16, the squared entries norm, which equals the norm on data of
  norm one;
- `_read_lengths` reversed (B17) by `test_the_rescaled_direction_...`;
- `y` returned as a copy (B22) by the `assertIs` checks;
- the frontend's F1, F2 and wrong-face mutants by the frontend tests.

## 2. The new tests, read

I read each new test against its reference. None compares the code with a copy of itself.
- **The converters (`test_jets.py::TestTheKindFirstConverters`).**
  - Analytic functions written out.
  - `polyder` along each axis.
  - An interpolating polynomial of the dense tensor's outputs.
  - `math.factorial` slot by slot, with the round trip.
  - The dtype rules: float32 kept, int64 to the default float, mixed precisions per mode.
  - 32 refusal rows with whole messages. Each fix runs against the ragged call it names; `nan` and `inf` in the packed padding give the clean values.
- **The functions of `data_preparation` (`TestTheKindFirstFunctions`).**
  - The norms against `np.linalg.norm`, block by block, and accepted by a batch's `check`.
  - The rescaled direction against the dense tensor at the rescaled sample, with two unequal lengths in both variable orders (this kills a swapped reading of the lengths).
  - The coordinates against the tensor whose Tucker cores are divided by the scales, and `y is y` for apply.
  - The round trip through `t3_unscale_coordinates`.
  - The frontend against the backend in safe and unsafe mode, with `check_coordinate_scales` patched to show the frontend goes through it.
  - The counts on the cubic tensor `(5, 5, 5)`, where a short `y` would otherwise be paired silently.
- **The refusal table (`TestTheRaggedOnlyHelpers`).** 90 rows, each with its whole message and its fix.
- **jax (`test_dispatch`).**
  - `jit` of all thirteen functions through `_check_jit_cases`.
  - Refusals raised while tracing.
  - One jax input among numpy ones.
  - The frontend's checks under `jit` in safe and unsafe mode.

The design's §5.1 items of part A are all present.

**The rename R2** is right. The list holds fourteen names at A and eleven at R, so a count in the test's name would be false at one of them. The tally shows the rename as one node gone and one new, which is explained.

## 3. Findings (all minor)

- **m1. R4, the frontend docstrings' `TypeError` for the scales' container, is false on A only.**
  - Place: `t3toolbox/fitting.py:594` and the `Raises` sections at `:622`, `:704`.
  - Measured on A: `fitting.apply_rescale_coordinates((), ww, y, np.ones((2, 5)))` raises `ValueError: scales must be a tuple or a list ...; got a ndarray`.
  - **I accept the window**, for three reasons. The docstrings are prose §2's end state. The window lies between two commits of a side branch that is squashed before it reaches `graded-messages`. And A's tests test only the scales rows whose words part R keeps.
  - The condition is on part R. Its frontend test must gain the container rows (`TypeError`, D1's words) for both faces, so that the docstring is checked when it becomes true.
- **m2. A small inexactness in the table's J4 row for `entries_data_block_norms`.**
  - Place: `tests/test_data_preparation.py`, `TestTheRaggedOnlyHelpers.rows`.
  - The fix it runs is `probe_data_block_norms((), [a[0] for a in v])`: the twin on the first slot of each mode at order `()`. That is not quite the call the message names.
  - The twin also runs on `v` itself at `()`, since any array leads with `F = ()`. Running that call would match "the named fix run to its end" exactly.
  - Harmless; no change needed in A. Part R's fold may tidy it.
- **m3. Memory contention during the review.** While my suite ran, two other processes ran on the machine: part T's implementer was running `pytest tests/test_optimizers_frontend.py` with its witness in `scratchpad/k6_partT/T`, and another session was running a Sphinx build (`/tmp/claude-1000/s/...`). Available memory dropped to about 2 GB at the suite's peak. Nothing failed, and the suite's result equals the builder's exactly. **For the orchestrator:** the rule "one heavy run at a time" held only by luck.

## 4. For part T and part R

- My suite run with the witness is **part T's "before" record**: `scratchpad/k6_build_reviewer/runs/A.gw*.jsonl` (2,063 nodes, 13,530 calls of K6 functions), with the log `runs/A_v.log.gz`. Keep both.
- Part T is checked against these by `b_witness.py compare runs/A runs/T` and by the tally.
- Decisions 163 and 164 rule my three points from the preparation. For part T, I will check the following:
  - the old names remain only in the R table's nodes;
  - the converters' `'entries'` subtests keep the old call;
  - no identity stand-in replaces a call.
- For part R:
  - the order of the frontend's checks, with its new row;
  - m1's container rows;
  - the fold of A's value tests, keeping every assertion that is not a duplicate (handover §5).
