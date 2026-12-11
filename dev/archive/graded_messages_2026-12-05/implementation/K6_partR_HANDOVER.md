# K6 part R: handover

2026-12-04, written by part R's closer on `k6-wip` (`HEAD` `f45e139a`, dev records only since part T's commit
`b066ec96`: `git diff --stat b066ec96 -- t3toolbox tests docs examples` was empty before the steps ran). Part R is in
the working tree, uncommitted: **21 files, `t3toolbox/` (8), `tests/` (10), `docs/` (3), +987 −1,588; nothing under
`examples/`, no new file** (`git diff --stat b066ec96`). K6 whole against the commit before part A (`984732a4`): 31
files, +2,424 −975. Built by `K6_DESIGN_NOTE.md` revision 1 (§3, §5.1 items 1, 6 to 11, §5.2's part R table, §5.3 M8
to M11, M13, M14, M17, M20, M21, §6, §7.1 "Part R", §7.3), `k6/prose_edits.md` §0 and §3, and the rulings of
`K_ARC_DECISIONS.md` 163 (3), 164 to 170 and the design review's n1, n2. Records: `k6/partR_progress.md` (the
builder, who wrote R1 to R11 and proved them on a scratch copy; the closer, who wrote R12 and put part R on the tree),
`k6/partR_records/`, the suite log `k6/partR_suite_v.log.gz`.

**The claim.** Part R is K6's end state: the five kind-switched helpers (`jets.derivatives_to_taylor`,
`taylor_to_derivatives`; `data_preparation.data_block_norms`, `rescale_direction`, `rescale_coordinates`), their
`fitting` re-exports and the frontend's own `fitting.rescale_coordinates` are deleted, with the private helpers of the
kind (`_require_kind`, `_kind_and_order`, `_KINDS`, `_arrays`, `_of_type_of_z`, `_scale_slots`);
`_prepare_derivative_data` runs on the new core; the carried refusals (C1 to C8, D1, D2, S2 and M4 of
`t3_unscale_coordinates`, decision 163 (3)'s F3) are in place; a geometry's `aligned_padded_frame` takes `timing` and
returns four elements always, `(frame, centers, movements, seconds)`, and the optimizers make one checked call of it
(`optimizers._aligned_padded_frame`, which refuses any other return in the optimizers' words; `inspect` is no longer
imported); the three dead nested copies of `backend/sampling_steps.py` are deleted; the texts of prose §3 and three
page passages. **It changes no value:** the battery, 5,620 cases bitwise against the commit before part A; every
other change is a refusal, each a row of the table (151 of 151 with its words and its fix run).

**How part R is made, and how to make it again.** Every change is a script in `k6/steps/`, each taking a tree's root
and asserting each replacement exactly once; nothing is written unless every assertion passed and every new line is
within 120 columns (or named):

    cd dev/graded_messages/implementation/k6/steps
    BASE=b066ec96 TREE=<dir> ./remake.sh R1_jets R2_data_preparation R3_fitting R4_tensors R5_geometry_optimizers \
        R6_sampling_steps R7_pages R8_tests_data_preparation R9_tests_jets R10_tests_texts R11_tests_padded_start \
        R12_tests_fold_and_labels R13_texts_pair_names

`remake.sh`'s header names this chain (and from `25b8ef96` with the twelve T steps first). On the working tree the
twelve steps ran in that order with the repository's root. **Checked:** the chain from `b066ec96` gives `t3toolbox/`,
`tests/`, `docs/`, `examples/`, `README.md`, `pyproject.toml` identical to the working tree (`diff -r`), but for the
other sessions' untracked files, the generated `docs/_build`, `docs/autoapi`, `docs/_static`, and `docs/make.bat`'s
line ends (equal with `\r` stripped); and from `25b8ef96` with T and R to the same tree.

## 1. What was built, step by step (against the note and the prose)

- **R1 `jets.py`, R2 `data_preparation.py`, R3 `fitting.py`, R4 the two tensor modules, R5 `geometry.py` and
  `optimizers.py`:** the designer's prototype (`k6/proto_edit_R.py`, its functions `jets`, `preparation`, `fitting`,
  `tensors`, `geometry`) copied by `ast` into the step form, verbatim, with two additions, each marked in its step:
  **R5** the review's n1 (the member's refusal, the protocol's text and the helper's docstring say "a tuple of four
  elements"); **R3** decision 163 (3): both frontend faces read the sample members' form before their widths, by a
  private reader `fitting._sample_widths` (named in `prose_edits.md` §0); a number among the sample's members is a
  `ValueError` "`<f>`: sample (mode i) has shape (); an input jet has at least one axis, its mode edge last"
  (decision 168 accepted the `ValueError`). `diff -r` of `t3toolbox/` against the prototype on the same base: only
  n1's three places and 163 (3).
- **R6 `sampling_steps.py`:** the three dead nested copies (`xi_dot_step` in `H_tilde_step`, `eta_top_step` in
  `H_tilde_dot_step`, `xi_gather_step` in `H_readout_step`), each from its banner comment to the line before the
  function's final `return` (D8; `dead_copies.py`: the module's AST equals the base's with exactly those three
  statements dropped; the nested `placed` in `_with_K`, which is read, stays).
- **R7 the pages:** `docs/aligned_padded_frame.md` "Timing the passes" (two sentences), `docs/fitting_and_optimization.md`
  §4.13's caution on a custom member, `docs/glossary.md`'s `ℓ` row. The prose's words, replaced as whole lines and
  re-wrapped (decision 168 accepted this; the glossary's row is one table line of 210 columns, as before).
- **R8 `tests/test_data_preparation.py`:** §5.2's nodes of this file; `wrong_scales` with an exception per row (D1's
  `TypeError` for a container, outer or a member's; decision 166: the container rows on both frontend faces); the
  backend's unchecked short list moved to the counts test's rows (item 10, `t3_unscale_coordinates` included);
  `TestTheRaggedOnlyHelpers` gains D1, D2, S2, M4 and F3 rows; `__all__` the final eleven; the fold of part A's
  `TestTheKindFirstFunctions` (decision 164; §2 below).
- **R9 `tests/test_jets.py`:** §5.2's nodes; the fold of `TestTheKindFirstConverters`' value tests into
  `TestDerivativeData` (`test_the_refusals` stays); new `TestTheModule::test_the_kind_switched_helpers_are_gone`
  (item 6) and `TestTheCarriedRefusals` (item 1's C rows, every fix run); decision 165's docstrings.
- **R10 the other test files:** `test_dispatch.py` loses the two "a packed probe array" converter cases (F7, now
  refused while tracing in part A's own test); `TestPaddedStartSeam` and `TestAlignmentTiming` unpack four (n2);
  `test_jax_absent.py`'s script without the entries kind's converter branch; decision 165's texts in
  `_derivative_data.py`, `test_frontend_sampling.py`, `test_type_laws.py`, `test_sampling_typed.py`,
  `test_block_sums.py`.
- **R11 `tests/backend/test_padded_start.py`:** item 7: `test_four_elements_off_and_on`; `test_every_call_passes_timing`;
  `test_a_member_that_reads_no_seconds`; `test_a_member_without_timing_meets_python_s_type_error`;
  `test_the_member_s_return_is_checked` (S1, n1: two, three, five elements and a list, through `padded_start`,
  `newton_cg(padded_from=)` and the `'cone'` reference); the four classes of the signature inspection go with it.
- **R12 (the closer; decisions 167, 168):** the fold's one lost assertion restored (the shape of probe norms given as
  a tuple); `test_dispatch.py`'s labels and locals that carried a deleted name renamed (§2.2).

- **R13 (after part R's review, its minor; texts only):** `check_coordinate_scales`' docstring, "the frontend's two
  ``rescale_coordinates`` functions" -> "the frontend's ``probe_`` and ``apply_rescale_coordinates`` functions"
  (re-wrapped over its two lines); `fitting.py`'s comment in `__all__`, "this module's own two rescale_coordinates" ->
  "this module's own probe_ and apply_rescale_coordinates" (two lines). The two modules' syntax trees equal R12's but
  for that docstring; their doctests pass (18); the paragraph renders with no docutils warning. Prose §3 marked.
  After it, `git grep -nw` of each deleted name under `t3toolbox/` finds nothing.

## 2. The tests

### 2.1 The fold (decision 164), assertion by assertion (`K6_partA_HANDOVER.md` §5 against the folded tests)


Restored: the shape `(d,)+F` (and `F`, `()`) of the norms **for probe data given as a tuple**, in
`TestEqualizing::test_the_block_norms_are_the_norms_of_the_blocks`, inside its existing subtest (every kind and
container; no subtest added). Nothing else was missing. Part A's test → where each assertion lives now:

`test_data_preparation.py::TestTheKindFirstFunctions`:
- `..._norms_of_the_blocks_in_the_block_shape`: ndarray (list, tuple) → `TestEqualizing::test_the_block_norms_are_the_norms_of_the_blocks`;
  shape: list → `::test_the_block_norms_have_the_block_shape`, tuple → `..._are_the_norms_of_the_blocks` (R12);
  values per block (list, tuple, three stacks, every jet shape, entries) → `..._are_the_norms_of_the_blocks`;
  the batch's `check` of the norms and of the equalizing weight → `..._have_the_block_shape` (list); for the tuple
  not repeated: `check` reads the block weight's shape only (`jets._read_block_weight`), the array is the same
  type and now has its shape asserted, and A's batch was given the list `y` in both cases.
- `..._weighted_blocks_of_real_data_have_norm_one` (apply kind) → `TestEqualizing::test_the_weighted_blocks_of_real_data_have_norm_one` (both kinds).
- `..._rescaled_direction_gives_the_data_of_the_same_tensor` → `TestRescaleDirection::test_the_rescaled_data_are_the_data_of_the_same_tensor`
  (the same seven cases, both kinds, every assertion; a duplicate once T converted it).
- `..._length_s_forms_and_the_dtype_of_the_rescaled_direction` (probe face) → `TestRescaleDirection::test_the_length_may_be_a_zero_dimensional_array_or_a_sequence` (both faces, the float32 rows).
- `..._rescaled_coordinates_give_the_data_...` (scales as a tuple) → `TestRescaleCoordinates::test_the_rescaled_data_are_the_data_of_the_tensor_in_the_new_coordinates`
  (list and tuple; tuple of `D`; the sample times the scales; the dense reference 1e-11; apply `y` is `y`; probe `y / scales`).
- `rescale_then_unscale_...` (apply kind) → `TestRescaleCoordinates::test_rescale_then_unscale_gives_back_the_data_in_the_original_coordinates` (both kinds; fitted and back, 1e-11).
- `..._lower_precision_...` (the apply face's row, float32 scales) → `TestRescaleCoordinates::test_the_result_has_the_lower_precision_of_the_arrays_that_meet` (all four rows).
- `test_the_frontend_functions_check_the_scales_and_give_the_backend_s_arrays` → whole, `TestRescaleCoordinates::` same name
  (parameters; same values, type, `is y`; the wrong scales now the class's table, a superset of A's six rows with
  the same patterns, plus the container rows with D1's `TypeError`; the widths off the sample; through the checker).
- `test_the_counts_of_the_per_mode_arguments_paired_by_index` → whole, `TestRescaleCoordinates::` same name (+ the
  `t3_unscale_coordinates` row and its fix).

`test_jets.py::TestTheKindFirstConverters` (each into `TestDerivativeData`):
- `test_an_analytic_function` (the probe kind, one exponent per coordinate) → `::test_an_analytic_function`, verbatim.
- `..._mixed_partial_derivatives_...` → `::test_against_mixed_partial_derivatives_of_a_polynomial_in_two_variables` (both kinds; derivatives per slot, round trip).
- `..._derivatives_of_the_dense_tensor_s_outputs` → `::test_against_derivatives_of_the_dense_tensor_s_outputs` (all three probe assertions, apply's two; + a tuple returned).
- `test_slot_by_slot_and_the_round_trip` (probe as tuple and list, a tuple returned) → `::test_slot_by_slot_and_the_round_trip`, verbatim.
- `test_the_dtype_is_kept_and_an_integer_array_becomes_the_default_float` → moved whole, `::test_the_dtype_of_the_converters_and_an_integer_array_becomes_the_default_float`.
- `test_the_refusals` → stays in `TestTheKindFirstConverters`.


### 2.2 The labels and locals renamed in `tests/test_dispatch.py` (decision 167; beyond the design's table)


`TestDispatch::test_jit_jets_and_data_preparation` (cases of `_jets_and_preparation_cases`; the subtest label is
`function=<case>` with `dtype`, and `numpy_argument` for each array argument; `<kind>` is `probe` and `apply`, `<o>`
`(3,)` and `(1, 2)`):

| before | after |
|---|---|
| `derivatives_to_taylor/<kind> <o>` | `<kind>_derivatives_to_taylor/<kind> <o>` |
| `taylor_to_derivatives/<kind> <o>` | `<kind>_taylor_to_derivatives/<kind> <o>` |
| `data_block_norms/<kind> <o>` | `<kind>_data_block_norms/<kind> <o>` |
| `rescale_direction/<kind> <o>` | `<kind>_rescale_direction/<kind> <o>` |
| `rescale_direction, the length an array/<kind> <o>` | `<kind>_rescale_direction, the length an array/<kind> <o>` |
| `rescale_coordinates/<kind> <o>` | `<kind>_rescale_coordinates/<kind> <o>` |
| `data_block_norms/entries ()` | `entries_data_block_norms ()` |
| `rescale_coordinates, no jets/probe` | `probe_rescale_coordinates, no jets` |
| `data_block_norms, no jets/apply` | `apply_data_block_norms, no jets` |

(27 cases of 63; the form `<name>/<kind> <o>` is the neighbours', e.g. `probe_data_metric/probe (3,)`.)

`TestDispatch::test_one_dispatch_over_all_the_inputs_of_a_call` (label `case=`):

| before | after |
|---|---|
| `derivatives_to_taylor` | `probe_derivatives_to_taylor` |
| `taylor_to_derivatives` | `probe_taylor_to_derivatives` |
| `data_block_norms` | `probe_data_block_norms` |
| `rescale_direction, a jax length` | `probe_rescale_direction, a jax length` |
| `rescale_direction, mixed data` | `probe_rescale_direction, mixed data` |
| `rescale_direction, one jax length of two` | `apply_rescale_direction, one jax length of two` |
| `rescale_coordinates, mixed scales` | `probe_rescale_coordinates, mixed scales` |

Locals of `_jets_and_preparation_cases` (span both kinds): `rescale_direction` → `direction_rescalers`,
`rescale_coordinates` → `coordinate_rescalers` (beside `to_taylor`, `to_derivatives`, `block_norms`). Texts:
`_kind_first_cases`' docstring "the frontend's two ``rescale_coordinates``" → "the frontend's ``probe_`` and
``apply_rescale_coordinates``" (re-wrapped); the trailing comment of the length-array case, which made a 123-column
line 130, moved to a line of its own above it ("the length: traced under jit; closed over in the mixed case"); the
`data_block_norms` case split over two lines (121 columns otherwise).


### 2.3 The suite against part T's, node by node (`partR_records/tally_partT_vs_partR_suite_{k1,labels}.txt`)

`k1/tally.py` (outcome and subtest count): 2,063 → 2,055 nodes, 50 differ; `label_tally.py` (outcome and the multiset
of subtest labels): 52 differ. Each, by its reason:

- **§5.2's table (the member's arity and its inspection):** `test_padded_start.py`
  `TestMemberTiming::test_three_elements_off_four_on` → `test_four_elements_off_and_on` (8 subtests each);
  `TestNewtonTimingAtTheSeam::test_untimed_calls_ask_for_nothing` → `test_every_call_passes_timing` (4);
  `::test_a_member_without_timing` (9) gone, `::test_a_member_that_reads_no_seconds` (2),
  `::test_a_member_without_timing_meets_python_s_type_error` (4), `::test_the_member_s_return_is_checked` (15) new
  (item 7, S1, n1).
- **§5.2's table (today's `kind` argument), `test_data_preparation.py`:** `TestRescaleDirection::
  test_no_jets_entries_an_unknown_kind_and_an_integer_order_raise` → `test_no_jets_and_an_integer_order_raise` (2);
  `TestRescaleCoordinates::test_entries_an_unknown_kind_and_an_integer_order_raise` → `test_an_integer_order_raises`
  (4, both faces of both tiers); `::test_check_coordinate_scales_passes_good_scales_and_raises_on_each_wrong_form`
  9 → 11 (the container rows, D1); `::test_the_frontend_rescale_coordinates_checks_the_scales_and_gives_the_backend_s_numbers`
  (6) → `::test_the_frontend_functions_check_the_scales_and_give_the_backend_s_arrays` (152: part A's test with the
  class's table of eleven rows, decision 166); `TestTheRaggedOnlyHelpers::test_every_refusal_with_its_words_and_its_fix`
  90 → 129 (D1, D2, S2, M4, F3 rows).
- **§5.2's table, `test_jets.py`:** `TestDerivativeData::test_the_dtype_is_kept_and_an_unknown_kind_raises` →
  `test_the_dtype_is_kept`; `TestFrontendReach::test_the_names_of_t3toolbox_fitting` 15 → 10 (the old names and the
  old `rescale_coordinates` gone). New: `TestTheCarriedRefusals::test_every_refusal_with_its_words_and_its_fix` (35),
  `TestTheModule::test_the_kind_switched_helpers_are_gone` (21).
- **§5.2's table, `test_dispatch.py`:** `test_jit_jets_and_data_preparation` 284 → 276: part T's labels renamed by
  §2.2's list equal part R's, less exactly the 8 "a packed probe array" converter cases (F7);
  `test_one_dispatch_over_all_the_inputs_of_a_call` 20 → 20: part T's labels renamed equal part R's.
- **The fold (decision 164):** `test_data_preparation.py::TestTheKindFirstFunctions`' nine nodes gone;
  `TestEqualizing::test_the_block_norms_are_the_norms_of_the_blocks` 9 → 39, `::test_the_weighted_blocks_of_real_data_have_norm_one`
  2 → 4; `TestRescaleCoordinates::test_rescale_then_unscale_gives_back_the_probe_values_in_the_original_coordinates`
  (3) → `::test_rescale_then_unscale_gives_back_the_data_in_the_original_coordinates` (6, both kinds);
  `::test_the_rescaled_data_are_the_data_of_the_tensor_in_the_new_coordinates` 6 → 12 (the tuple scales);
  `::test_the_counts_of_the_per_mode_arguments_paired_by_index` new here (6, with the `t3_unscale_coordinates` row);
  `TestRescaleDirection::test_the_length_may_be_a_zero_dimensional_array_or_a_sequence` 7 → 16.
  `test_jets.py::TestTheKindFirstConverters`' five value nodes gone; `TestDerivativeData::test_an_analytic_function`
  0 → 3, `::test_slot_by_slot_and_the_round_trip` 44 → 60 (the containers; the entries kind's cases gone, §5.2),
  `::test_the_dtype_of_the_converters_and_an_integer_array_becomes_the_default_float` new (12, moved whole).
- **A loop over a shrunk list of public names:** `test_data_preparation.py::TestPublicNames::
  test_every_public_name_is_a_function_of_the_module` 14 → 11; `test_jets.py::TestTheModule::
  test_every_public_function_has_a_doctest` 18 → 16.
- **Labels that carry a file and line, moved or removed by part R's edits; no assertion changed (decision 170):**
  `test_contractions_interpreter.py::TestJetContractDerivedStrings::test_the_literal_call_sites_pass_the_record_and_the_form`
  and `::TestJetLiteralsStayInJetContract::test_every_P_literal_is_a_jet_contract_literal`, 93 → 91 each: their
  labels are `site='backend/sampling_steps.py:<line>'`; mapped through the line changes of the file
  (`partR_records/tools/sitemap_labels.py`; record `partR_records/sites_labels_moved_partT_vs_partR.txt`) every
  other label of part T is the same site at its new line, and the two gone are the `jet_contract` literals inside the
  deleted dead copies of `xi_dot_step` (part T's `:312`, `'PWo,KCio->PWKCi'`) and `eta_top_step` (`:679`,
  `'PWCa,Caib,PWKCb->WKCi'`); the module-level originals keep their sites and strings.
  `backend/test_optimizers.py::TestOracleSeam::test_want_is_a_literal_at_every_query` (13 both): `line='1875'` →
  `'1878'`, the same `lm.oracle.query(...)` call, three lines lower after R5.

No node is red; no other node differs.

## 3. The evidence

| what | command | result |
|---|---|---|
| **the suite**, working tree | `PYTHONPATH=$PWD python -B -m pytest tests/ -v -n 2 -p no:cacheprovider` (18:35 to 19:17 CT) | **2,047 passed, 7 skipped, 1 xfailed, 95,856 subtests, 0 failed** (41:21); log `k6/partR_suite_v.log.gz`; part T: 2,055 passed, 95,790 subtests |
| tally against part T | `k1/tally.py`, `k6/partT_records/tools/label_tally.py` on the unzipped logs | §2.3 |
| the gate without its suite | `run_gate.sh --detach -n 2 -l <dir> doctest-modules doctest-quickstart doctest-pages examples sphinx` | module doctests 349 passed; quickstart 0 failed; pages 48 files, 0 failed (the other session's `docs/howdoi/` included); examples 14, 0 failed; **Sphinx 1 warning, in the other session's page** `docs/howdoi/index.md:125` (`local id not found in doc 'howdoi/orthogonalize'`), none in ours; logs `partR_records/gate/` |
| Sphinx without the other session's pages | `remake.sh` from `b066ec96` with R1 to R12, plus `CHANGELOG.md` (the release notes include it; `remake.sh` archives no other top-level file), `python -m sphinx -W --keep-going -b html docs <out>` | **0 warnings**; log `partR_records/gate/sphinx_archive_copy.log.gz` |
| the pages as rendered | the built HTML of the three passages | the code span `(frame, centers, movements, seconds)`, broken over a source line, renders as one span; the paragraphs read whole; the glossary row renders in its table |
| deleted names in the built HTML | a word search for the five names in every `.html` (both builds) | one page: `check_coordinate_scales`' docstring, "the frontend's two `rescale_coordinates` functions" (the pair-naming prose of prose §3, a literal: no role; reworded by R13); no role to a deleted name anywhere |
| the examples' output | part T's gate logs against part R's, timing lines aside | 366 of 374 lines compared, equal; 7 of 14 files byte-identical |
| the slow tier, serially | `run_gate.sh --detach -l <dir> slow` (`T3TOOLBOX_SLOW_TESTS=1 pytest tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py tests/test_sampling_uniform.py -q`) | **81 passed, 28,795 subtests, 0 failed** (28:58, 20:24 to 20:53 CT); the 2 warnings are the library's "adam on a manifold geometry" warning, asked for by the sweep; `partR_records/gate/slow.log.gz` |
| the floor (`tttt`: Python 3.9, numpy 1.22, jax 0.4.30) | each changed test file alone, `tests/test_dispatch.py` last | Python 3.9.19, numpy 1.22.4, jax 0.4.30, single process (no xdist there): `test_padded_start` 39 passed, `test_block_sums` 4, `test_data_preparation` 32, `test_frontend_sampling` 12, `test_jax_absent` 5, `test_jets` 29, `test_sampling_typed` 15, `test_type_laws` 10, **`test_dispatch` 114 passed, 1 skipped** (32:02), **0 failed** (21:00 to 21:27 CT); `partR_records/floor_logs.tgz` |
| the battery | `battery.py compare` on the working tree against the record saved on `984732a4` | **5,620 cases (5,408 numpy, 212 jax), 0 differ**; `partR_records/battery_compare_base_vs_worktree.txt` |
| the refusal table | `PYTHONPATH=<tree> python -B refusals.py` | **151 of 151 rows pass** (words, exception, every fix run); `partR_records/refusals_worktree.txt`, the same as the builder's `refusals_R.txt` |
| the dead copies | `dead_copies.py <part T> <working tree>` | the three removed, `placed` left; AST equal to part T's with exactly those dropped; `partR_records/dead_copies_T_vs_worktree.txt` |
| the scan | `k6_sites.py <working tree>` | section A (calls of a deleted name) empty; by word, before R13 only the pair-naming prose (`data_preparation.py:1042`, `fitting.py:123`, a comment; R13 names the two functions there), after it only the absence tests of `test_jets.py` (`:870`, `:909`); `partR_records/sites_worktree.txt` (= `sites_R12.txt`) |
| the surface and the imports | `partR_records/tools/surface.py 984732a4 <working tree>` | §7.3 exactly; `data_preparation` also imports `numbers` (named in the note's §1, not in §7.3's list); `optimizers` loses `inspect`; `partR_records/surface_base_vs_worktree.txt` |
| `typ.Any` | `any_count.py 984732a4 <working tree>` | 25 removed, 5 added; §6 |
| the mutants | `mutants_R.py <scratch copy equal to the tree> <python>` | **12 of 12 killed** (M8, M8b, M9, M10, M10b, M10c, M11, M13, M14, M17, M20, M21); `partR_records/mutants_worktree_copy.txt`; the copy restored, equal to the tree |
| the remake | `remake.sh` from `b066ec96` with R1 to R12 | identical to the working tree (above) |

## 4. Departures, rulings and choices

**The builder's (from `k6/partR_progress.md`; it did not number them; these are what it built beyond the prototype
and the prose):** (1) R7 replaces whole lines and re-wraps the pages' paragraphs, where the prototype's old texts
ended mid-line and left lines of 121 to 163 columns (accepted, decision 168); (2) the glossary's row stays one table
line of 210 columns; (3) R3's private reader `fitting._sample_widths` and its `ValueError` for a number among the
sample's members (decision 163 (3); words accepted, decision 168); (4) the test steps carry their new texts inline
(no `new_tests/` file), with a helper `_edit.between`; (5) the fold's placement: part A's frontend and counts tests
moved whole into `TestRescaleCoordinates`, its converters' dtype test moved whole into `TestDerivativeData` and
renamed `test_the_dtype_of_the_converters_and_an_integer_array_becomes_the_default_float`.

**Mine (the closer's), all in R12:** the restored assertion (decision 168); the label and local renames (decision
167), with three small text changes beyond labels: `_kind_first_cases`' docstring names the frontend's two functions
(re-wrapped); the length-array case's trailing comment, which would have made a 130-column line, moved onto a line of
its own above the case ("the length: traced under jit; closed over in the mixed case"); one case split over two lines
(121 columns otherwise). Not changed, ruled by the orchestrator: the module-level dicts `RESCALE_DIRECTION`,
`RESCALE_COORDINATES`, `FRONTEND_RESCALE_COORDINATES` (tables keyed by kind, family names).

**The rulings built:** 163 (3) (R3, the F3 rows); 164 (the fold, §2.1); 165 (the tests' texts, R8 to R10); 166 (the
container rows for both frontend faces, R8); 167 (the labels, R12, §2.2); 168 (the restored assertion; the
`ValueError` and the re-wrap accepted); 170 (the three label nodes); the review's n1 (R5's words "a tuple of four
elements", R11's rows) and n2 (`test_dispatch`'s and `test_padded_start`'s docstrings on the arity).

## 5. What changes for a caller (part T against part R)

The five names and `fitting.rescale_coordinates` are gone (an `AttributeError`; their kind-first successors exist
since part A). `check_coordinate_scales` raises a `TypeError` for a wrong container (a packed array, a
`PackedVectors`, a list or tuple member), where it raised a `ValueError`; `t3_unscale_coordinates` refuses another
container, another count and a uniform `x`; C1 to C8 refuse in the words of prose §0; a number among the
sample's members on the frontend faces is a `ValueError` (was a raw `IndexError`). A custom geometry's
`aligned_padded_frame` must take `timing` and return a tuple of four; another return is refused in the optimizers'
words, and a member without `timing` meets Python's `TypeError` (the signature is no longer inspected). Every call
that still runs gives part T's values bitwise (the battery; the examples' output).

## 6. The `typ.Any`s left in the signatures part R wrote or changed (for the maintainer's audit)

25 removed with the deleted functions and helpers; 5 added; listed by `any_count.py` (`partR_records/any_count_base_vs_worktree.txt`):
- `jets._is_packed_vectors(value)`, `_require_one_array(value)`, `_require_probe_data(value)`,
  `_require_ragged(value)`: one each, the argument as a caller passed it (the point of a checker is that it may be
  anything).
- `optimizers._aligned_padded_frame`: `geom: typ.Any` added (the fit's geometry, only for its class name in the
  message: a geometry is duck-typed); the six it had (`x_old`, `hint`, the options' values, the frame, centers and
  movements in the return) unchanged.
- `ManifoldGeometryOps.aligned_padded_frame`, `UniformManifoldGeometryOps.aligned_padded_frame`: `hint` (opaque),
  unchanged in count.

## 7. Left to K7 and P19, by name

**K7 (decision 168):** `None` or a string among the sample's members gets the shape's `ValueError` on the frontend
faces where the layer's rule would make it a `TypeError`; a list or tuple member of the sample is accepted where a
list or tuple member of the scales is refused (the design leaves sample members unchecked: a question, not a finding).

**P19 (note §7.3; plan §9):** the upgrade note for a custom geometry's `aligned_padded_frame` (it takes the keyword
`timing` and returns `(frame, centers, movements, seconds)`, `seconds` `None` unless `timing=True`; the centers since
P16, the keyword and the fourth element since K6; another arity is refused in the optimizers' words);
`docs/naming_conventions.md` (the kind-first preparation names); the narrative of `fitting_and_optimization.md` §4.6;
for a user of the branch (not released), the deleted names and their successors: `derivatives_to_taylor(kind, ...)` →
`probe_` / `apply_derivatives_to_taylor`, `taylor_to_derivatives` likewise, `data_block_norms` → `probe_` / `apply_` /
`entries_data_block_norms`, `rescale_direction` → `probe_` / `apply_rescale_direction`, `rescale_coordinates` (backend
and frontend) → `probe_` / `apply_rescale_coordinates`; the entries kind's converters have no successor.
Also for §7.3's record: `data_preparation` imports `numbers` (in the note's §1, missing from §7.3's list).

## 8. How to reproduce

The remake (top of this file); the suite and the tally (§3's commands; part T's log `k6/partT_suite_v.log.gz`); the
evidence tools in `k6/` (`battery.py compare <record>` with the record saved by `battery.py save` on `984732a4`;
`refusals.py`; `dead_copies.py`; `k6_sites.py`; `any_count.py`; `mutants_R.py` on a scratch copy) and
`k6/partR_records/tools/` (`surface.py`, `tally.py`, `nodes.sh`, `maplabels_R12.py`, `sitemap_labels.py`). The battery
record itself is not in the repository (10 MB): `battery.py save` on a `git archive 984732a4` remakes it.

## 9. What I did not check

The floor's `-q` logs do not report subtests or the reason of `test_dispatch`'s one skip (the floor is not the CI floor leg's numpy 1.26; CI checks that after the push). The other session's `docs/howdoi/index.md` warning is theirs (not fixed, as the brief says). The examples
were compared with part T's output, not with the commit before part A (part T's handover did that). I did not reread
the library's diff line by line against `prose_edits.md` §3 (the builder's `diff -r` against the prototype stands for
it, and the reviewer's preparation compared its own build); the mutants were run once, on a copy equal to the tree.

## 10. Left running

Nothing. Scratch: `/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k6_partR_close/`
holds only logs (the scratch trees deleted); what matters is in `k6/`. The other sessions' untracked files
(`docs/howdoi/`, `dev/howdoi/`, `dev/validator/`, ...) untouched.
