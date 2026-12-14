# K6 part R: the reviewer's plan

Part R's build reviewer (Claude), 2026-12-04, prepared before the handover, on scratch copies of part R's eleven
steps (`k6/steps/`, `f084d718`). Scratch: `scratchpad/k6_partR_reviewer/` (`pre/` = `984732a4`, the commit before part
A; `base/` = `25b8ef96`, part A; `T/` = part A + the twelve T steps; `R/` = `T/` + `R1`..`R11`; `out/` records;
`mut/` my mutants' copy). My tools: `k6/reviewer_tools/c_*`.

## 1. When the handover comes, in this order

1. `free -m` (> 4 GB available, else wait). Freeze the working tree (`b_snap.sh`), `diff -rq` it against a remake
   (`BASE=<T's commit> remake.sh R1_jets ... R11_tests_padded_start` plus any step the handover adds): every run below
   is on that tree.
2. **Started first, detached:** the suite `-v -n 2` with the witness, `b_suite.sh <frozen> runs/R`, waited on by
   its PID (`tail --pid`). Nothing else heavy while it runs.
3. While it runs (light, one process): the static checks (§2 bars 5, 6), the fold (`c_fold.py`), reading the diff and
   the handover.
4. After it: the gate without its suite (module doctests, quickstart, pages one by one, examples, Sphinx `-W`), the
   built HTML searched for the deleted names and the three changed pages read rendered; then delete `sphinx_html`.
5. **The slow tier, serially, on its three files** (`CLAUDE.md`: `test_oracle_sweep.py`,
   `backend/test_uniform_curvature.py`, with `T3TOOLBOX_SLOW_TESTS=1`, `-p no:cacheprovider`, single process): the
   member is on `newton_cg(padded_from=)`'s and the cone's path.
6. The floor (`b_floor.sh`, env `tttt`): the changed test files, `test_dispatch.py` by `-k` on its changed tests only,
   and the changed modules' doctests.
7. The mutants: the builder's `k6/mutants_R.py` and mine (`c_mutants.py`), on a copy, single process.

## 2. The bars, each with its check

1. **No value moved.** `battery.py save` on `pre/`, `compare` on R (5,620 cases); `k6_today.py compare` pre against
   R (359 bitwise); `b_extra.py` (f32 and `--x64`) on R; `c_member.py record` on pre and on R, `compare`: the stock
   members' first three elements (ragged, uniform, shared ragged, shared uniform; from `x_old` and the zero tensor;
   `timing` absent, `False`, `True`) and the optimizers' untimed results with a padded start and the cone
   (`padded_start`, `newton_cg(padded_from=, g0_reference='cone')` timed and untimed, `gradient_descent`'s cone, the
   uniform `newton_cg(use_jit=True)`), canonical (bitwise). The suite's witness against part T's run: every K6 call
   outside the nodes of note §5.2 SAME.
2. **Every refusal is the table's.** `refusals.py` (151 rows: type, the whole message, the fix run to its end);
   `c_jit_refusals.py`: the same rows inside `jax.jit`, the table's arrays traced (the S1 rows are eager). The table's
   two added rows (F3) read against my decision below.
3. **Nothing lost in the tests.** The tally by node and subtest label (`k3/reviewer_tools/r2_tally.py`), part T's run
   against part R's: every difference in note §5.2's table, the fold (decision 164), a loop over a shrunk `__all__`,
   or **the label renames of decision 167 (listed in the handover)**. `c_fold.py T R`: every assertion of T without a
   verbatim match in R read by hand against `K6_partA_HANDOVER.md` §5's list, item by item. The 17 old-name calls of
   `partT_progress.md` gone with their subject only.
4. **The member.** `c_member.py arity` on the frozen tree: 2, 3, 5 elements, a list of four, `None`, a generator (the
   library's words); a namedtuple of four and a `**kwargs` member returning four (run, equal to the stock member's); a
   member without `timing` (Python's `TypeError`); a member raising inside (its own error, not hidden): through
   `padded_start`, `newton_cg(padded_from=)` untimed and timed, `gradient_descent`'s cone. Stock geometries with
   `timing` on and off and the uniform jit: bar 1's `c_member.py`.
5. **The deletions complete and announced.** `k6_scan.py` and a word `grep` over library, tests, docs, examples (the
   pair-naming prose and the absence tests only); source roles to a deleted name (none); the built HTML grepped for
   the five names; the list for P19 (the member's upgrade line) in the handover; what a 2026.5.0 user meets (note
   §3.6: the member only).
6. **Form.** `r4_static.py pre R`: the surface exactly §7.3's (7 + 4 + 11 added, 3 + 2 + 5 removed), the import graph
   (`data_preparation` gains `contractions`; `inspect` gone from `backend/optimizers`), `typ.Any` (22 removed, 5 added
   by signature; `any_count.py`: 25 / 5 by header); `dead_copies.py T R`; each changed module's doctests; the changed
   pages read rendered and as source; the signatures' three columns; no line over 120.

## 3. Entry 167's two points, decided before seeing the work

**(1) A number among the sample's members, on the ragged frontend faces: a `ValueError`.** The sample is a
sequence of `d` input jets, each an array `F_in_i + W + (N_i,)`: the container is the sequence, and on the ragged
layer a member that is a number is read as a 0-d array (entry 89: numbers and numpy scalars are accepted wherever
the member test stands and are 0-d arrays). The container is right; the member's shape is wrong (no mode edge), and
a wrong shape is a `ValueError` (entry 85 (c)). Entry 152 is about another position: on the uniform layer the sample
IS the container (one array is due), so a float standing for the whole sample is a wrong container, a `TypeError`.
The two rules do not pull apart once the position is named. Consistency inside the same functions: D1 already makes
a number among the scales' members a `ValueError` "has shape ()". What I check: `1.0`, `3`, `np.float64(1.0)` and
`np.array(1.0)` give the same type and the same words, the mode named; an object that is neither a number nor an
array (`None`, a string) is not "a number" and by the same rules (85 (f), 89: an object that is not its array stays
a `TypeError`) should not get the shape words. Measured on my R copy: all six give `ValueError ... has shape ()`; so
`None` and a string get the number's words: a minor finding at most (no wrong answer). A list or tuple member of the
sample runs (read as an array, its width right): the scales' rule (D1) makes such a member a `TypeError`; for the
sample the design leaves members unchecked (§3.2): a question, not a finding.

**(2) Re-wrapping a page's paragraph in a step: acceptable**, with checks. "Comments are content" protects what a
re-wrap can break: aligned columns and ASCII diagrams in code, where a line break is meaning. A Markdown paragraph's
line breaks carry none: the renderer joins them. What can break: a line that starts with a block marker after the
wrap (`- `, `* `, `+ `, `1. `, `#`, `>`, `|`, four spaces), a link split between `]` and `(`, a wrap inside a doctest
or code fence, a table row (the glossary's: left as one long row, accepted). Checks: the words of each replaced
paragraph equal prose §3's R87 to R89 token for token (done on my copy: equal); no wrapped line starts with a block
marker (done: none); the rendered HTML of the three passages read after the Sphinx build (the code span
`` `(frame, centers, movements,\nseconds)` `` renders as one span with a space); no other line of the pages moved.

## 4. My mutants (`c_mutants.py`, each with the test that must kill it)

| mutant | edit | killed by |
|---|---|---|
| C1, C2, C3 | the member's check loosened: 5 accepted; 3 accepted; a list accepted | `test_the_member_s_return_is_checked` |
| C4, C5, C6 | `timing` not passed from `_padded_start`; from `_cone_reference`; passed only when `True` | `test_every_call_passes_timing` |
| C7 .. C10 | a count dropped: `y` in the probe coordinates; the apply coordinates; `t3_unscale_coordinates`; the frontend's `y` | the counts test, `TestTheRaggedOnlyHelpers` |
| C11 .. C14 | a container check dropped: the apply face's `scales`; `t3_unscale_coordinates`' `scales`; the checker's member; the frontend's `y` | `TestTheRaggedOnlyHelpers`, `TestRescaleCoordinates` |
| C15 | `t3_unscale_coordinates`' uniform refusal dropped | `TestTheRaggedOnlyHelpers` (M4) |
| C16 .. C18 | a deleted name restored (jets, data_preparation, fitting) | `TestTheModule`, `TestPublicNames`, `TestFrontendReach` |
| C19, C19c | the apply face returns a copy of `y`: killed; with the fold's two `assertIs(..., y)` removed: must survive (the control: the folded assertions are the ones that kill it) | `TestRescaleCoordinates` |

## 5. Measured on my copies before the handover (the steps as of `f084d718`)

Battery 5,620 / 0 differ (pre vs R); `k6_today` 359 bitwise, 0 differ; `c_member` 41 / 41 the same (the stock
members' first three, ragged, uniform, shared both; the optimizers with a padded start and the cone, timed, untimed
and the uniform jit); `refusals.py` 151 / 151; `c_jit_refusals` 146 / 146 under `jit` (5 S1 rows eager; 23 rows see
numpy constants); `c_member arity` as designed (2, 3, 5: `ValueError`; list, `None`, generator: `TypeError`; namedtuple
and `**kwargs` of four: run, the stock result; no `timing`: Python's `TypeError`; an error inside: its own); the eleven
kind-first backend bodies identical to part A's by `ast` (so `b_extra`'s part-A evidence carries); surface, imports,
`typ.Any` as §7.3; dead copies as designed; the changed modules' doctests 132 passed; no added line over 120 but the
glossary's table row; my mutants 20 / 20 as expected (C19c the control survives); the builder's 12 / 12 killed.
The fold (`c_fold.py`): every item of `K6_partA_HANDOVER.md` §5 found in R, but one assertion: part A's
`norms.shape == (d,) + F` for the probe norms **given as a tuple** (R keeps the shape for the list case in
`test_the_block_norms_have_the_block_shape` and the tuple's values, not the tuple's shape): minor.

## 6. What I would question in the design (read fresh)

- The prose's §0 closing sentence still lists "a member of a sample that is a number" as not refused: after F3 that
  is true of the backend faces only. If the sentence reached a docstring, it is a finding.
- `_aligned_padded_frame`'s message for `None` reads "returned a NoneType": "returned None" would read better (minor).
- `_aligned_padded_frame`'s return comment now says the centers are "None if the geometry has none" (was "if the
  member returns none"): the protocol's own words, so consistent; not a finding.
- Decision 167's label renames in `tests/test_dispatch.py` are not in the eleven steps as of `f084d718` (my R copy
  still has `'derivatives_to_taylor' + tag` and friends): they must come with the handover, listed.
