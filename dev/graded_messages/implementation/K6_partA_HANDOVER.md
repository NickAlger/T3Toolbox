# K6 part A: handover

2026-12-04, the part A implementer, on `k6-wip` (`HEAD` `a2eb848c`. Part A's base is `984732a4`; the one commit between
them adds dev files only: `git diff --stat 984732a4 a2eb848c -- t3toolbox tests docs examples` is empty). Part A is in
the working tree, uncommitted: **7 files changed** (`t3toolbox/backend/jets.py`, `backend/data_preparation.py`,
`fitting.py`; `tests/test_jets.py`, `test_data_preparation.py`, `test_dispatch.py`, `test_import_graph.py`), no file
added or deleted under `t3toolbox/`, `tests/`, `docs/`, `examples/`. Built from `K6_DESIGN_NOTE.md` revision 1 (§7.1
"Part A"), `k6/prose_edits.md` §2 and §0's rows of part A; rulings `K_ARC_DECISIONS.md` 160 to 162. Progress record:
`k6/partA_progress.md`. Scratch: `scratchpad/k6_partA/` (`base`, `tree`, `logs/`).

**How part A is made, and how to make it again.** Every change is a script in `k6/steps/` that takes a tree's root,
asserts each replacement exactly once, and writes nothing unless every assertion passed and every new line is within
120 columns (`_edit.py`, a copy of K5's). The library's texts are `k6/steps/new_code/*.py.txt` (the fragments of the
designer's `k6/proto/`, split by their markers, verbatim); the new tests' are `k6/steps/new_tests/partA_*.py.txt`.

    cd dev/graded_messages/implementation/k6/steps
    BASE=984732a4 TREE=<scratch dir> ./remake.sh A1 A2 A3 A4_tests

On the working tree the four steps were run in that order with the repository's root (`python3 -B stepN.py ROOT`);
`diff -r` of `t3toolbox/ tests/ docs/ examples/` between the remade tree and the working tree shows nothing but the other
sessions' untracked files (`docs/howdoi/`, `examples/howdoi/`), `docs/_build`, `docs/_static` and `docs/make.bat`'s line
endings (unmodified in git: a checkout artefact).

## 1. What was built, step by step

- **A1, `backend/jets.py`.** After `_lowest_precision_dtype`: the readers `_is_packed_vectors`, `_require_ragged`,
  `_require_probe_data`, `_require_one_array`, `_require_same_count`. Before `derivatives_to_taylor`: the core
  `_factorial_scaled` (today's `_scale_slots` loop body). Before `derivative_block_weight_to_taylor`: the four
  converters `probe_derivatives_to_taylor`, `apply_derivatives_to_taylor`, `probe_taylor_to_derivatives`,
  `apply_taylor_to_derivatives`; their names in `__all__` after `taylor_to_derivatives`. Nothing of today's is touched
  (the module docstring, `_prepare_derivative_data`, K1's words: part R).
- **A2, `backend/data_preparation.py`.** `probe_data_block_norms`, `apply_data_block_norms`, `entries_data_block_norms`
  (before `equalizing_weight`); `_read_lengths`, `_read_direction_order`, `probe_rescale_direction`,
  `apply_rescale_direction` (before `rescale_coordinates`); `probe_rescale_coordinates`, `apply_rescale_coordinates`
  (before `t3_unscale_coordinates`); each name in `__all__` beside the one it replaces; imports `numbers`,
  `contractions` and `jets`' five readers.
- **A3, `fitting.py`.** The nine backend names re-exported (imports and `__all__`, beside the names they replace); the
  frontend's own `probe_rescale_coordinates` and `apply_rescale_coordinates` (before the banner "Layer dispatch for the
  model") and in `__all__`. Today's `rescale_coordinates` and the module docstring untouched (part R).
- **The texts are prose §2's, exactly**: `make_prose_texts.py` on the designer's prototype reproduces prose §2 (checked
  first), and `diff -r` of `t3toolbox/` between `proto_edit.py ROOT A` and A1 to A3 on the same base is empty.
- **A4_tests** (§2 below): the two pinned lists A extends, and the new tests.

## 2. The tests (note §5.1's items of part A; §5.2's two pinned lists)

Each new test is checked against a reference independent of the code under test: `math.factorial` slot by slot, an
analytic function written out, `numpy.polynomial.polyder`, an interpolating polynomial of the dense tensor's outputs,
`numpy.linalg.norm`, the dense sampling functions, `t3_unscale_coordinates`, and for the refusals the whole message
(`assertRaisesRegex(error, '^' + re.escape(words) + '$')`) with the named fix run against the ragged call it names.
Values are numpy-only; jax is in `test_dispatch.py`.

- **`tests/test_jets.py`.** `TestTheKindFirstConverters` (item 2 and item 1's converter rows), 6 tests: an analytic
  function (both kinds); the mixed partials of a polynomial in two variables by `polyder` (both kinds); the derivatives
  of the dense tensor's outputs (both kinds); slot by slot against `math.factorial` and the round trip over the file's
  `CASES` (probe in a list and a tuple; tuple out); the dtype (float32, float64, int64 to the default float; a probe
  object's modes each their own); `test_the_refusals`: J1 (one packed array, `nan`/`inf` in the padding, a
  `PackedVectors`, a number, a dict), J2, J3 (a size-1 jet axis, no mode axis), J4 (a list, a tuple, a
  `PackedVectors`: the fix the probe twin, on `.unpack()`), J5, J7, each fix run to its end (32 rows).
  `TestFrontendReach::test_the_kind_first_names_of_t3toolbox_fitting` (item 6): the nine re-exports are the backend
  functions, the two own are not, with the backend's parameters, every name in its module's `__all__`.
- **`tests/test_data_preparation.py`.** `TestTheKindFirstFunctions`, 10 tests: the norms of each kind against
  `numpy.linalg.norm` in the block shape, accepted by a batch's `check` (norms and equalizing weight); the weighted
  blocks of real data of norm one (both kinds); the rescaled direction is the data of the same dense tensor, with two
  different lengths in both orders of the variables (kills M15); the length's five forms and the dtype; the rescaled
  coordinates are the data of the tensor in the new coordinates, `apply_rescale_coordinates` returning `y` itself; the
  round trip with `t3_unscale_coordinates` (both kinds); the precision rule; the frontend's two (item 5): the backend's
  parameters, the backend's arrays exactly in safe and unsafe mode, each wrong form of the scales whose words part R
  keeps (six rows) refused in both modes, the widths read off the sample, the call through `check_coordinate_scales`;
  the counts (item 10) on a cubic tensor `(5, 5, 5)` (where a short `y` would be read silently) and F2 on `(4, 5, 6)`.
  `TestTheRaggedOnlyHelpers::test_every_refusal_with_its_words_and_its_fix` (item 1): J1 to J5, J7 to J10, S2 of the
  new functions, F1's sample rows (the sample's form named before wrong scales are read), F2: 90 rows, every fix run.
  `TestPublicNames`: `__all__` with both sets (fourteen names).
- **`tests/test_import_graph.py`**: `data_preparation`'s set gains `contractions` (and the comment says why).
- **`tests/test_dispatch.py`** (item 8), in `TestDispatch`: `_kind_first_cases` and `test_jit_the_kind_first_preparation_functions`
  (the eleven functions and the frontend's two through `_check_jit_cases`: jit, eager jax, float32 kept with x64 on, each
  argument held outside the trace in turn, numpy's numbers); `test_the_kind_first_probe_functions_refuse_a_packed_array_while_tracing`
  (the probe faces given one packed tracer; the apply faces a tuple of tracers);
  `test_one_dispatch_over_all_the_inputs_of_a_kind_first_call` (one jax array among numpy ones, the numbers the
  all-numpy call's); `test_the_kind_first_frontend_rescale_coordinates_under_jit` (the scales' checks and F2 raised
  while tracing, in safe and unsafe mode).

## 3. The evidence

| check | command | result |
|---|---|---|
| texts | `make_prose_texts.py` on `proto_edit.py ROOT A`, against prose §2; `diff -r` prototype vs A1 to A3 | identical; identical |
| module doctests | `python -B -m doctest` of `jets`, `data_preparation`, `fitting` (scratch) | pass |
| battery, in process | `PYTHONPATH=tree python -B k6/battery.py inprocess` | **5,620 cases (5,408 numpy, 212 jax), 0 differ, 0 raised**; the entries kind's old converters return the data as given |
| battery, base vs A | `battery.py save` on `base`, `compare` on `tree` | 5,620 compared, 0 differ |
| today's names | `today_verdicts.py` on `base` and on `tree` | identical, 150 lines (and identical to the design's record `k6/today_verdicts_533168b7.txt`) |
| refusal table | `refusals.py` on `tree` | 94 of 149 pass: every J row, S2 of the new functions (6), the unchanged D1 rows (4), C4's kept words; the 55 others are part R's (C1 to C8, D1's container rows, D2, M4, S1, S2 of `t3_unscale_coordinates`) |
| mutants | `python3 -B k6/mutants_A.py TREE PYTHON` | **14 of 14 KILLED** (M1 to M7, M12, M15, M16, M18, M19, and M2b, M12b: M2 against the module's table, M12 on the apply face); record `scratchpad/k6_partA/logs/mutants_A.txt` |
| touched files alone (scratch) | pytest each file | `test_jets` 31 passed / 305 subtests; `test_data_preparation` 40 / 452; `test_import_graph` 10 / 54; `test_dispatch` 115 / 1,090 (19:38 at `-n 2`) |
| **the suite, working tree** | `pytest tests/ -v -n 2` (detached) | **2,055 passed, 7 skipped, 1 xfailed, 95,790 subtests, 0 failed** (40:07); log `k6/partA_suite_v.log.gz` |
| tally vs K5's final suite | `k1/tally.py k5/partR_final_suite_v.log(.gz) k6/partA_suite_v.log` | 2,042 → 2,063 nodes; 25 differ, each named below |
| surface | `scratch/surface.py` (every module's `__all__` and t3toolbox imports), base vs A | exactly the 22 new names (eleven backend, eleven in `fitting`) and the one edge `data_preparation → contractions`; nothing removed |
| `typ.Any` | `any_count.py base tree` | 0 removed, 4 added: `value: typ.Any` of `_is_packed_vectors`, `_require_ragged`, `_require_probe_data`, `_require_one_array` (prose §5: a refuser takes any object to refuse it; K2's `packing` readers the precedent). Left in the headers A writes: none other |
| gate without the suite | `run_gate.sh --detach -n 2 -l scratchpad/k6_partA/logs/gate doctest-modules doctest-quickstart doctest-pages examples sphinx` | doctest-modules **PASS 355 passed**; doctest-quickstart **PASS** (1 file, 0 failed); doctest-pages **PASS** (47 files incl. the other sessions', 0 failed); examples **PASS** (14 examples, 0 failed); Sphinx `-W` **PASS** (0 warning or error lines). *Read by the orchestrator when the gate ended (14:02 CT); the logs are kept as `k6/partA_records/gate_logs.tgz`; the Sphinx output is deleted.* |
| floor (`tttt`) | the new and changed test files, serially | Run by the builder (Python 3.9.19, numpy 1.22.4, jax 0.4.30, serially): the three changed modules' doctests pass; `test_jets.py` 31 passed, `test_data_preparation.py` 40 passed, `test_import_graph.py` 10 passed; `test_dispatch.py` started and stopped unfinished on reading the note (left to the reviewer). Logs `k6/partA_records/floor_partial_logs.tgz`. |

**The tally's 25 nodes**: 22 new (the 6 + 1 of `test_jets`, the 10 + 1 of `test_data_preparation`, the 4 of
`test_dispatch`); `TestPublicNames::test_the_public_names_are_these_seven` gone and `::test_the_public_names_are_these`
new (the pinned list, renamed: §4 R2); two nodes whose subtests iterate a module's `__all__` gain subtests:
`TestPublicNames::test_every_public_name_is_a_function_of_the_module` (7 → 14) and
`test_jets.py::TestTheModule::test_every_public_function_has_a_doctest` (14 → 18). The other pinned list,
`test_import_graph.py::...::test_the_jet_and_preparation_modules_import_downward`, changed its assertion and has no
subtests, so the tally does not list it. No node is red; no node of today changed outcome.

## 4. Readings, departures and choices

- **R1. The library is the prototype's, verbatim** (prose §2). I read every function against today's code it moves:
  each new function calls today's array-level core on the same arrays, with the array module chosen over the same
  inputs; the battery is the evidence. No text was changed.
- **R2. `TestPublicNames::test_the_public_names_are_these_seven` renamed `test_the_public_names_are_these`.** A holds
  fourteen names and R eleven: a count in the name is false at one of them, and the name without one holds at both.
  The tally shows it as one node gone and one new.
- **R3. A's new value tests (items 2 to 4) overlap today's tests once part T converts them.** They exist because a
  test of today's names cannot kill a mutant of the new functions on A (M3 to M7, M15). After T, today's
  `TestDerivativeData`, `TestEqualizing`, `TestRescaleDirection` and `TestRescaleCoordinates`, converted, test the same
  functions against the same kinds of oracle. **For the orchestrator (part T or R): keep both (cheap: under 2 s), or
  fold A's into the converted classes in R.** I recommend folding in R: one class per subject.
- **R4. An interim text of A's (the window until R): the frontend functions' docstrings state D1's exception.**
  `fitting.probe_rescale_coordinates`' docstring says "Scales that are not a tuple or a list raise a `TypeError`" and
  both list `TypeError` for the scales' container; on A, `check_coordinate_scales` still raises today's `ValueError`
  for them (D1 is part R's). True after R; A's tests therefore test only the scales' rows whose words R keeps, and R
  adds the container rows with D1's words (note §5.2). Not a text that cannot be built: prose §2 is the end state's.
- **R5. Item 1's rows split between two files** as the note places them: the converters' in `test_jets.py`, the norms',
  the rescalings' and the frontend's in `test_data_preparation.py`. Both follow `k6/refusals.py`'s rows (the designer's
  draft) with their own data, and each lambda binds its loop values as defaults (the carryover's pitfall; one of mine
  had it in a first draft and was fixed before any run).
- **R6. Item 8's jax tests are new methods of `TestDispatch`, beside `_jets_and_preparation_cases`** (which part T
  converts): `_kind_first_cases` reuses `_check_jit_cases`. Today's "packed probe array" cases of the old converters
  stay (F7's acceptance, R's to turn into refusals); the new functions' refusal of a packed tracer is its own test.

## 5. What part A leaves to parts T and R

- **T**: the 93 test calls, `test_jax_absent`'s 6 lines, `_derivative_data.py`, the 15 example calls and the two page
  doctests (prose §4), on A's library. A's new tests already call only the new names: T leaves them alone (R3,
  ruled).
- **R**: the deletions (the five functions, the frontend's `rescale_coordinates`, `_require_kind`, `_kind_and_order`,
  `_KINDS`, `_arrays`, `_of_type_of_z`, `_scale_slots`); `_prepare_derivative_data` on `_factorial_scaled` and the
  readers; C1 to C8, D1, D2, M4, S2 of `t3_unscale_coordinates`; the member and the optimizers (S1, n1, n2); the dead
  copies; every text of prose §3 (the module docstrings of `jets`, `data_preparation`, `fitting`); `TestPublicNames`
  to the final eleven; `fitting`'s and `jets`' `__all__` without the old names; R4's window closes there.
- **R3, ruled (the orchestrator): R folds A's value tests into the converted classes**, keeping every assertion that
  is not a duplicate. What is not a duplicate of today's tests, and must survive the fold:
  - `test_jets.py::TestTheKindFirstConverters`: the probe kind in `test_an_analytic_function` (one exponent per
    coordinate, today apply only); the probe object given as a tuple and as a list, a tuple returned, in
    `test_slot_by_slot_and_the_round_trip`; `test_the_dtype_is_kept_and_an_integer_array_becomes_the_default_float`
    (int64 to the default float, a probe object's modes each in its own precision; today one apply row);
    `test_the_refusals` whole (no T test has these rows).
  - `test_data_preparation.py::TestTheKindFirstFunctions`: the probe norms given as a tuple; the apply kind in
    `test_the_weighted_blocks_of_real_data_have_norm_one` (today probe only); the length's forms and the dtype for the
    probe kind (today apply only); the coordinates with the scales as a tuple; the apply kind in the round trip (today
    probe only); the apply face's precision row; the whole of
    `test_the_frontend_functions_check_the_scales_and_give_the_backend_s_arrays` (the parameters, the backend's
    arrays per face) and `test_the_counts_of_the_per_mode_arguments_paired_by_index` (no T test has them).
  - `TestTheRaggedOnlyHelpers`, `TestFrontendReach::test_the_kind_first_names_of_t3toolbox_fitting` and the four
    `test_dispatch.py` methods stay as they are (R completes the first with its C, D, M4 and S1 rows if it wishes, and
    the second loses nothing).
  - With R4: A's frontend test gains the container rows of the scales, with D1's words.

## 6. What I did not check

- The slow tier (not A's: the note puts it in R, on the member's path).
- Part T's and R's steps on top of A (not written yet).
- The witness of values per test that the design review suggests for T (not A's).

## 7. Left running

*Nothing (the orchestrator's note, 14:02 CT): the gate ended green and its Sphinx output is deleted; the floor run
is the build reviewer's.* The scratch trees are kept for the review (`scratchpad/k6_partA/base`, `tree`).
