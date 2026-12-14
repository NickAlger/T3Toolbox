SIGN OFF

# K6 part R: review, round 1

Part R's build reviewer (Claude), 2026-12-04. Under review: the uncommitted diff of `t3toolbox/` (8 files), `tests/`
(10) and `docs/` (3) on `k6-wip` against part T's commit `b066ec96`. Plan: `k6/PARTR_REVIEWER_PLAN.md`. Handover:
`K6_partR_HANDOVER.md`. Scratch: `scratchpad/k6_partR_reviewer/`: `F/` is the working tree frozen at 21:28 CT
(`b_snap.sh`); `R2/` is the remake; `pre/` is `984732a4` (the commit before part A); `T/` is part T; `runs/` and
`out/` hold the records. My tools are `k6/reviewer_tools/c_*`.

**Reproduction, checked first.** `BASE=b066ec96 TREE=R2 remake.sh R1_jets ... R12_tests_fold_and_labels` gives the
frozen tree's `t3toolbox/`, `tests/`, `docs/` and `examples/` exactly (`diff -rq`). The only exceptions are the other
sessions' files and `docs/make.bat`'s line ends.

Against my own preparation copy (R1 to R11, made before the handover), the library and the pages are identical.
R12 changes two test files only. Every library-level record from my preparation is therefore a record of the final
tree; I reran the refusal table (plain and under `jit`) and the static diff on the final tree to confirm it.

**Verdict: SIGN OFF.**
- **No value moved.** I compared on five fronts: the designer's battery, my record of the old functions' values, the
  member and the optimizers with a padded start and the cone, and the suite's own calls of the K6 functions (the
  witness against part T's run). Every comparison is bitwise. The only differences are refusals that are rows of the
  table.
- **Every refusal is the table's**, with its whole message and its named fix run, and the same holds under `jax.jit`.
- **Nothing is lost in the tests.** The tally by node and label against part T's run has every difference accounted
  for, the fold holds assertion by assertion, and every label rename is checked.
- **The deletions are complete.** The public surface, the imports and the `typ.Any` count are §7.3's.

I found no blocking or should-fix finding. Two minors are in §8: one sentence of a rendered docstring, and one of
the handover's records.

## 1. The suite and the tally

The suite ran on `F/` (`b_suite.sh`: `-v -n 2`, with the witness `b_witness`).

**Result: 2,047 passed, 7 skipped, 1 xfailed, 95,856 subtests, 0 failed (38:21). These are the closer's counts.**
The one warning is the library's own "adam on a manifold" warning.

**The tally** (`k3/reviewer_tools/r2_tally.py`, part T's log `k6_build_reviewer/runs/T_v.log.gz` against mine):
- I wrote the list of nodes allowed to differ, `c_expect_R.txt`, from note §5.2, §5.1, decisions 164 and 167, and the
  shrunk loops, before seeing the build.
- Totals: 0 OUTCOME, 0 RELABELLED, 2,025 SAME.
- Every GONE (22), MORE (8), FEWER (4 of 6) and CASES-DIFFER (1 of 2) node is on that list.
- The 7 NEW nodes not on the list are the renamed or folded destinations of listed nodes:
  - `test_an_integer_order_raises`;
  - `test_no_jets_and_an_integer_order_raise`;
  - `TestRescaleCoordinates::test_rescale_then_unscale_gives_back_the_data_...`, `::test_the_counts_...` and
    `::test_the_frontend_functions_...`;
  - `TestDerivativeData::test_the_dtype_is_kept` and `::test_the_dtype_of_the_converters_...`.
- **The three nodes off my list are decision 170's, judged:**
  - `test_contractions_interpreter.py`'s two `jet_contract` site loops, 93 → 91. The two sites gone are the literals
    inside the deleted dead copies. The module-level originals keep theirs: `'PWo,KCio->PWKCi'` stands at
    `sampling_steps.py:319` in `xi_dot_step`, and `'PWCa,Caib,PWKCb->WKCi'` at `:679` in `eta_top_step`. Each string's
    count drops by exactly one (2 → 1 and 6 → 5).
  - `test_optimizers.py::TestOracleSeam::test_want_is_a_literal_at_every_query`: label `line='1875'` becomes `'1878'`.
    It is the same `lm.oracle.query(lm.frame, lm.batch, ('f_resolution',), ...)` line, three lines lower after R5.
  - Accepted, as ruled.

**Decision 167's label renames, checked label by label:**
- `test_jit_jets_and_data_preparation`: I mapped part T's 284 labels through the renaming rule (the kind put before
  the old name; the three cases with no jets renamed by hand from the handover's list). They equal part R's 276
  labels plus exactly the 8 "a packed probe array" converter cases, which F7 deletes.
- `test_one_dispatch_over_all_the_inputs_of_a_call`: 20 → 20, seven keys renamed. I read each against its call; every
  label now names the function the case calls (`'%s_...' % label`, where `label` is the case's kind).

## 2. Bar 1: no value moved

| check | tree(s) | result |
|---|---|---|
| `battery.py save` / `compare` | `pre` / final library | **5,620 cases (5,408 numpy, 212 jax), 0 differ** |
| `k6_today.py compare` | `pre` / final library | **359 bitwise, 0 differ** (253 old rows with no successor) |
| `c_member.py compare` | `pre` / final library | **41 / 41 the same** (see below) |
| the suite's witness | part T run / part R run | see below |
| the eleven kind-first backend bodies (`ast`, docstrings aside) | part A / final | identical, so `b_extra.py`'s 3,688 extra cases from part A carry over |

**`c_member.py`** covers:
- the stock members' first three elements: ragged, uniform, shared ragged and shared uniform; from `x_old` and from
  the zero tensor; with `timing` absent, `False` and `True`;
- the optimizers, canonical and with the clock dropped: `padded_start`; `newton_cg(padded_from=, g0_reference='cone')`
  untimed and timed; `gradient_descent`'s cone; the uniform `newton_cg(use_jit=True)`.

**The suite's own calls** (`b_witness`), part T's records against mine:
- Of part R's 13,273 recorded calls of a K6 function, 13,048 have an input that part T also recorded.
- 13,030 of those give the identical result.
- The other 18 are all the frontend `probe_rescale_coordinates` with scales in a wrong container: `RAISE ValueError`
  became `RAISE TypeError`. That is D1, a row of the table.
- The witness's DIFFER and ONLY classes are all nodes of the expected list (the fold, §5.2), where the tests' own
  inputs changed.

## 3. Bar 2: every refusal is the table's

- `refusals.py` on the final tree: **151 of 151**. That is the type, the whole message and every named fix run to
  its end against the ragged call; it includes n1's "a tuple of four elements" and F3.
- `c_jit_refusals.py`: the same rows inside `jax.jit`, with the table's arrays traced. **146 of 146** are raised while
  tracing, with the same type and words. The 5 S1 rows are eager by nature; 23 rows bind numpy constants.
- **F3, judged** (decision 168 accepted my decision made before the build): `1.0`, `3`, `np.float64(1.0)` and
  `np.array(1.0)` among the sample's members give the same `ValueError` with the mode named. `None` and a string get
  the same words; that is carried to K7.

## 4. Bar 3: nothing lost in the tests

- **The fold** (`c_fold.py T F`, every assertion of part T with no verbatim match in R, read by hand against
  `K6_partA_HANDOVER.md` §5):
  - every listed item is present in R;
  - R12's restored assertion now matches;
  - what remains unmatched is either a subject that went on purpose (the `kind` argument, the entries converters,
    the old arity) or a duplicate merged into a loop (the same assertions with other seeds).
  - The handover's §2.1 map agrees with mine.
- **The 17 old-name calls** of `partT_progress.md` are gone with their subjects only. The scan finds no call of a
  deleted name.
- **My mutants** (`c_mutants.py`, a copy of the library, single process): **20 of 20 as expected**.
  - C1 to C3: the member's check loosened (5 accepted, 3 accepted, a list accepted).
  - C4 to C6: `timing` dropped at the padded start or at the cone, or passed only when true.
  - C7 to C10: one count dropped per pairing.
  - C11 to C14: one container check dropped per argument.
  - C15: `t3_unscale_coordinates`' uniform refusal dropped.
  - C16 to C18: a deleted name restored in `jets`, `data_preparation` or `fitting`.
  - C19: the apply face returns a copy of `y`. It is killed by the fold's `assertIs(..., y)`.
  - C19c is the control: with those two assertions removed, C19 survives.
  - The named nodes are green unmutated, and the copy was restored identical.
- **The builder's mutants** (`mutants_R.py`): 12 of 12 killed on my copy.

## 5. Bar 4: the member

`c_member.py arity` (custom geometries through `padded_start`, `newton_cg(padded_from=)` untimed and timed, and
`gradient_descent`'s cone):

| member returns | result |
|---|---|
| a tuple of 2, 3 or 5 | `ValueError`, the table's whole words naming `MyGeometry` |
| a list of four, `None`, or a generator | `TypeError` |
| a namedtuple of four; a `*args, **kwargs` member returning four | runs, bitwise the stock member's result |
| no `timing` keyword | Python's `TypeError ... unexpected keyword argument 'timing'` |
| raises inside | its own `RuntimeError`, not hidden |

The stock geometries (ragged, uniform, shared) with `timing` on and off, and the uniform jit run, are bar 1's
`c_member` rows. Every call passes `timing`, so the three call sites are covered.

## 6. Bar 5: the deletions, complete and announced

- `k6_scan.py` and a word `grep` over the library, tests, docs and examples (the other sessions' pages aside) find
  only:
  - the pair-naming prose (`data_preparation.py:1042`, `fitting.py:123`, a comment);
  - the absence tests;
  - the test tables keyed by kind (left as they are by ruling).
- No source role points to a deleted name.
- **The built HTML.** I built Sphinx `-W` on the remade copy plus `CHANGELOG.md`: 0 warnings. A word search of every
  page for the five names finds one page, `check_coordinate_scales`, and the sentence there is m1.
- The list for P19 is in the handover §7: the member's upgrade line, the `naming_conventions` page, and the
  successors for a user of the branch.
- A user of 2026.5.0 meets only the member (note §3.6). Every deleted name is unreleased.

## 7. Bar 6: form, texts, pages

- **Static** (`r4_static.py pre F`), exactly §7.3:
  - surface: 7 + 4 + 11 names added, 3 + 2 + 5 removed;
  - imports: `data_preparation` gains `contractions`; `backend/optimizers` loses `inspect`; no cycle;
  - `typ.Any`: 22 removed and 5 added by signature (`any_count.py`: 25 and 5 by header). The new one is `geom` in
    `_aligned_padded_frame`, as listed.
  - `numbers` is imported in `data_preparation`, as the note's §1 says.
- `dead_copies.py T R`: the three copies are gone, `placed` is kept, and the syntax tree is otherwise equal.
- **Doctests:** the changed modules' doctests, 132 passed on my copy (the closer's full count is 349). The three changed pages' doctests pass
  (`aligned_padded_frame`, `glossary`, `fitting_and_optimization`).
- **Line length:** no added line is over 120 columns but the glossary's table row (as before).
- **Signatures:** `_sample_widths` and `_aligned_padded_frame` have their three aligned columns.
- **The re-wrapped page paragraphs:** their words equal prose §3's R87 to R89, and no wrapped line starts with a
  block marker. Rendered: each reads whole, and the code span broken over a source line,
  `(frame, centers, movements, seconds)`, renders as one `<code>`. The glossary's row renders in its table.

## 8. Findings (minor)

- **m1. A rendered docstring names a deleted function as a literal.**
  - Place: `t3toolbox/backend/data_preparation.py:1042`, `check_coordinate_scales`: "the frontend's two
    ``rescale_coordinates`` functions call this checker".
  - The sentence is true of the family, but in code font it names a function that no longer exists. The literal two
    lines above, ``unscale_coordinates``, is a real method name of both classes, so the parallel misleads.
  - R12 itself reworded the same phrase in `test_dispatch.py`'s docstring to "the frontend's ``probe_`` and
    ``apply_rescale_coordinates``".
  - Resolve: the same rewording here (and in the comment at `fitting.py:123`, which is not rendered), now or in P19.
    It is prose §3's signed-off text, so the choice is the orchestrator's.
- **No slip in the handover's records** that I could find. Its counts match my run: 2,047 passed, 95,856
  subtests, 52 nodes differing by label (6 + 2 + 22 + 8 + 14 in my tally's classes).

## 9. What I ran, and what is left running

All single process, or `-n 2` for the suite, one heavy run at a time:
- **The suite**, with the witness: green (§1). The witness was compared with part T's records.
- **Sphinx `-W`** on the remade copy: 0 warnings. The built HTML was deleted afterwards.
- **The page doctests** of the three changed pages: green.
- **The slow tier**, serially on its three files (`test_oracle_sweep.py`, `backend/test_uniform_curvature.py`,
  `test_sampling_uniform.py`, with `T3TOOLBOX_SLOW_TESTS=1`): **81 passed, 28,795 subtests** (39:31).
- **The floor** (`tttt`: Python 3.9, numpy 1.22, jax 0.4.30), each changed test file alone:
  - `test_padded_start` 39, `test_block_sums` 4, `test_data_preparation` 32, `test_frontend_sampling` 12,
    `test_jax_absent` 5, `test_jets` 29, `test_sampling_typed` 15, `test_type_laws` 10;
  - `test_dispatch.py`, by `-k` on its six changed tests: 7 passed;
  - the changed modules' doctests: 110 passed;
  - 0 failed.
- **Library-level checks:** the battery, `k6_today`, `c_member` (record, compare, arity), `refusals.py`,
  `c_jit_refusals.py`, `r4_static.py`, `dead_copies.py`, `any_count.py`, `k6_scan.py`, `c_fold.py`.
- **Mutants:** mine (20) and the builder's (12), on a copy.

Nothing of mine is left running. The working tree is as I found it: I wrote only this file,
`k6/PARTR_REVIEWER_PLAN.md`, `k6/reviewer_tools/c_*` and the carryover section.

**K6 can be squashed and pushed as it stands.** m1 is a one-line rewording; it can go in the squash or in P19.
