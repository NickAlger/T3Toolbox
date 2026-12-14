# K6 part R: progress (the part R implementer, from 2026-12-04 15:25 CT)

Part R is the end state of K6 (`K6_DESIGN_NOTE.md` §7.1 "Part R"). Built on a scratch copy only (part T was going
onto the working tree at the same time); nothing under `t3toolbox/`, `tests/`, `docs/`, `examples/` of the working
tree touched by this part.

## Where things are

- Scratch: `S=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k6_partR/`:
  `T/` part T remade (`BASE=25b8ef96`, the twelve T steps); `R/` = T + the R steps; `P/` = T + the designer's
  `proto_edit_R.py` (for the diff); `B/` the library at `984732a4` (battery save); `gen/` the steps as built;
  `tools/` one-off generators. Not durable: what matters is in `k6/steps/` and `k6/partR_records/`.
- **The library steps** (`k6/steps/stepR1_jets.py` ... `stepR7_pages.py`): R1, R2, R4, R5 are the designer's prototype
  functions (`proto_edit_R.py`'s `jets`, `preparation`, `tensors`, `geometry`) copied verbatim by `ast` into the
  step form (`edit`/`cut_def` in memory over `_edit.Files`, each old text asserted once, the 120-column check).
  Additions on top, each marked in its step: **R5** the review's n1 (the member's refusal, the protocol's text and
  the helper's docstring say "a tuple of four elements"); **R3** decision 163 (3) (both frontend faces read the
  sample's members' form before their widths, by a private reader `fitting._sample_widths`; a number in the sample is
  a `ValueError` "`<f>`: sample (mode i) has shape (); an input jet has at least one axis, its mode edge last").
  **R6** (`sampling_steps.py`, the dead copies) and **R7** (the pages) written by hand: R7 replaces whole lines (the
  prototype's old texts ended mid-line and left lines of 121 to 163 columns), the prose's words unchanged, the rest of
  each paragraph re-wrapped; the glossary's row is a table row (accepted long line).
- `diff -r` of `t3toolbox/` against the designer's prototype on the same base: only n1's three places and 163 (3).

## Proven so far (light, one process at a time)

- Steps apply from `25b8ef96` + T; module doctests of the eight changed modules pass (optimizers: 71 passed); pages
  `fitting_and_optimization`, `aligned_padded_frame`, `glossary`, `numerical_contracts`, `entries_apply_probe` pass.
- `refusals.py` (edited: n1's words in `PROTOCOL`; the two F3 rows of decision 163 (3)): **151 of 151**.
- `battery.py save` on `984732a4`, `compare` on R: **5,620 cases, 0 differ**.
- `dead_copies.py T R`: the three removed, `placed` left; the AST equal to the base's with those three dropped.

## The tests (steps written, 15:30 to 15:50 CT)

- `stepR8_tests_data_preparation.py`, `stepR9_tests_jets.py`, `stepR10_tests_texts.py` (test_dispatch, test_jax_absent,
  the decision-165 texts of five files), `stepR11_tests_padded_start.py`. New texts inline in the steps (no
  `new_tests/` file: each is a region replaced by `_edit.between`, a helper added to `_edit.py`, or a `sub`).
- The fold (decision 164): `test_data_preparation.py::TestTheKindFirstFunctions` dissolved into `TestEqualizing`,
  `TestRescaleDirection`, `TestRescaleCoordinates` (its frontend test and counts test moved whole into the last);
  `test_jets.py::TestTheKindFirstConverters` keeps `test_the_refusals` only, its value tests folded into
  `TestDerivativeData` (its dtype test moved whole, renamed `test_the_dtype_of_the_converters_and_...`).
- New classes/tests: `test_jets.py::TestTheCarriedRefusals` (C1 to C8), `TestTheModule::test_the_kind_switched_helpers_are_gone`;
  `test_data_preparation.py::TestTheRaggedOnlyHelpers` gains D1, D2, S2, M4, F3 rows; `test_padded_start.py`: S1
  (`test_the_member_s_return_is_checked`), `test_every_call_passes_timing`, `test_a_member_that_reads_no_seconds`,
  `test_a_member_without_timing_meets_python_s_type_error`.
- `k6/mutants_R.py` written (M8, M8b, M9, M10, M10b, M10c, M11, M13, M14, M17, M20, M21).
- Light proof so far: `test_data_preparation.py` 32 passed, 518 subtests; `test_jets.py` 29 passed, 305 subtests (R).
  Scans: `k6_sites.py R`: section A empty (no call of a deleted name anywhere); by word only the pair-naming prose,
  `test_dispatch`'s subTest labels and local dict names (T's, kept), and the absence tests. `any_count.py B R`: 25
  removed, 5 added (prose §5). Surface and imports (`tools/surface.py`): §7.3 exactly, plus `numbers` (note §1).

## The scratch-copy build proven (16:27 CT)

Remade from scratch (`remake.sh`'s part R command, `BASE=25b8ef96`, the twelve T steps then R1 to R11): identical to
the incrementally built tree. The working tree's `t3toolbox/`, `tests/`, `examples/`, `docs/` (part T, uncommitted, at
16:27) equal the scratch T but for the other sessions' files: the R steps apply to it as they stand.

Records in `k6/partR_records/` (tools in `tools/`: `nodes.sh` a `-v -rA` run of one file, `tally.py` the node and
subtest-label diff, `surface.py`, `gen_steps.py` the one-off that wrote R1, R2, R4, R5 from the prototype):
- every changed test file alone, single process, on T and on R: all green on R. Nodes and labels
  (`labels_T_vs_R.txt`, `labels_dispatch_T_vs_R.txt`): every difference is §5.2's table, the fold (decision 164) or a
  test that loops over a module's `__all__` (`TestPublicNames::test_every_public_name_is_a_function_of_the_module`
  14 -> 11, `test_jets.py::TestTheModule::test_every_public_function_has_a_doctest` 18 -> 16);
  `test_jit_jets_and_data_preparation` 284 -> 276 subtests (the 8 packed-converter cases); `test_frontend_sampling`,
  `test_type_laws`, `test_sampling_typed`, `test_block_sums`, `test_jax_absent` unchanged node for node.
- `mutants_R.txt`: 12 of 12 killed (M8, M8b, M9, M10, M10b, M10c, M11, M13, M14, M17, M20, M21).
- `refusals_R.txt` 151 of 151; `battery_compare_base_vs_R.txt` 5,620 / 0 differ; `dead_copies_T_vs_R.txt`;
  `any_count_R.txt` (25 removed, 5 added); `surface_base_vs_R.txt`; `sites_R.txt` (section A empty).

## Next (after part T's commit; the tree and the machine for the gate)

1. Apply the R steps to the working tree: `cd k6/steps && for k in R1_jets R2_data_preparation R3_fitting R4_tensors
   R5_geometry_optimizers R6_sampling_steps R7_pages R8_tests_data_preparation R9_tests_jets R10_tests_texts
   R11_tests_padded_start; do python3 -B step$k.py /home/nick/repos/T3Toolbox; done` (first check
   `git diff --stat <T's commit> -- t3toolbox tests docs examples` is empty), then `diff -r` against a remade tree.
2. The gate: suite `-v -n 2` (tally against part T's log by node and label: the differences must be those above),
   module doctests, quickstart, pages one by one, examples (six call K6 names), Sphinx `-W`, **the slow tier serially**
   on its three files (`CLAUDE.md`), the floor (`tttt`: the changed test files); then `K6_partR_HANDOVER.md`.

## The closer, job 1 (from 2026-12-04 16:48 CT; scratch copy only, nothing on the working tree)

Scratch: `/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k6_partR_close/`:
`treeT` (= `BASE=25b8ef96` + the twelve T steps; `diff -r` against the working tree's `tests/`, `docs/`, `examples/`,
`t3toolbox/` at 16:50: equal but for the other sessions' files, the ignored `docs/_build`, `docs/autoapi`, and
`docs/make.bat`'s line ends (git's CRLF conversion; equal modulo `\r`)); `treeR11` (+ R1 to R11); `tree` (+ R12);
`logs/`; `nodes.sh`, `labels.py`, `maplabels.py`.

**Step `stepR12_tests_fold_and_labels.py`** (added to `remake.sh`'s part R command). Proven: remade from `25b8ef96`
with T, R1 to R12: identical to `tree`; R1 to R12 on `treeT`: identical too.

### 1. The fold, assertion by assertion (`K6_partA_HANDOVER.md` §5 against the folded tests)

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

### 2. Decision 167: the labels and locals of `tests/test_dispatch.py` (records `k6/partR_records/labels_R12.txt`)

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

Proof (single process): `test_jit_jets_and_data_preparation`, `test_one_dispatch_over_all_the_inputs_of_a_call`,
`test_jit_the_kind_first_preparation_functions` by `-k`: 3 passed, 452 subtests, before and after; the labels
before, renamed by this list, are the labels after, node by node (`tools/maplabels_R12.py`). 63 case labels, unique.

**Other test files** (scan for a deleted name as a word, any case): none in a label or a local. Left, as they are:
the two absence tests of `test_jets.py` (`:870`, `:909`, the names as strings, their subject). **Unsure, left for the
orchestrator:** the module-level dicts `RESCALE_DIRECTION`, `RESCALE_COORDINATES` (`test_data_preparation.py:61-62`,
`test_type_laws.py:42-43`) and `FRONTEND_RESCALE_COORDINATES` (`test_data_preparation.py:63`): tables keyed by kind,
named for the family in capitals like their neighbours `BLOCK_NORMS`, `TO_TAYLOR`; part T's names.

`test_data_preparation.py` whole: 32 passed, 518 subtests, before and after R12 (same nodes and labels).
`k6_sites.py` on `tree`: section A empty; `test_dispatch.py`'s by-word list now only `check_coordinate_scales` and
`aligned_padded_frame` (record `k6/partR_records/sites_R12.txt`). Mutants not rerun: no mutant's test is touched
(`mutants_R.py` runs `test_padded_start`, `TestTheRaggedOnlyHelpers`, `TestTheCarriedRefusals`,
`TestRescaleCoordinates::`).

**Next (job 2, on the orchestrator's word):** as "Next" above, with the twelve R steps (R12 last).

**The orchestrator on job 1 (2026-12-04, after 16:56 CT):** accepted as built (the restored assertion, the label
list, the three small text changes: named in the handover). The unsure case ruled: `RESCALE_DIRECTION`,
`RESCALE_COORDINATES`, `FRONTEND_RESCALE_COORDINATES` stay (capitalised tables keyed by kind, family names like their
neighbours). Job 2 waits for the orchestrator's word (part T reviewed and committed first); nothing heavy until then.

## The closer, job 2 (from 2026-12-04 18:33 CT; on the working tree)

- Part T committed `b066ec96`; `git diff --stat b066ec96 -- t3toolbox tests docs examples` empty; scratch `treeT`
  equal to it. R1 to R12 applied to the working tree (one accepted long line: the glossary's `ℓ` row, 210 columns);
  `diff -r` against scratch `tree`: equal (other sessions' files, `docs/_build`, `autoapi`, `_static`, `make.bat`'s
  line ends aside). 21 files, +987 -1,588 against `b066ec96`.
- ast-only evidence on the working tree (records in `partR_records/`): `dead_copies_T_vs_worktree.txt` (three
  removed, `placed` left, AST equal otherwise); `any_count_base_vs_worktree.txt` (25 removed, 5 added);
  `surface_base_vs_worktree.txt` (§7.3 plus `numbers`); `sites_worktree.txt` (= `sites_R12.txt`; section A empty).
- **The suite** `PYTHONPATH=$PWD python -B -m pytest tests/ -v -n 2 -p no:cacheprovider` (18:35 to 19:17 CT):
  **2,047 passed, 7 skipped, 1 xfailed, 95,856 subtests, 0 failed** (41:21); log `k6/partR_suite_v.log.gz`.
  Tally against `k6/partT_suite_v.log.gz`: `k1/tally.py` 50 nodes differ, `label_tally.py` 52
  (`partR_records/tally_partT_vs_partR_suite_{k1,labels}.txt`). All but three as the lists; **three not named
  by the lists, each read:** `test_contractions_interpreter.py::TestJetContractDerivedStrings::
  test_the_literal_call_sites_pass_the_record_and_the_form` and `::TestJetLiteralsStayInJetContract::
  test_every_P_literal_is_a_jet_contract_literal` (93 -> 91 subtests; labels `site='backend/sampling_steps.py:<line>'`:
  every other label is the same site moved by the deleted lines; the two gone are the `jet_contract` literals of the
  dead copies of `xi_dot_step` (`:312`) and `eta_top_step` (`:679`), whose module-level originals keep theirs
  (`partR_records/sites_labels_moved_partT_vs_partR.txt`, `tools/sitemap_labels.py`));
  `backend/test_optimizers.py::TestOracleSeam::test_want_is_a_literal_at_every_query` (13 subtests both; label
  `line='1875'` -> `'1878'`: the same `oracle.query` call, `optimizers.py` 3 lines longer above it). `test_dispatch`:
  `test_jit_jets_and_data_preparation` = T's labels renamed by the list minus the 8 packed-probe-array cases (§5.2);
  `test_one_dispatch_...` = T's renamed. Reported to the orchestrator before going on.
- Decision 170: the three nodes accepted ("labels that carry a file and line, moved or removed by part R's edits").
- **The gate without its suite** (`run_gate.sh --detach -n 2 -l scratch/gate doctest-modules doctest-quickstart
  doctest-pages examples sphinx`, 19:22 to ~20:20 CT): modules 349 passed; quickstart 0 failed; pages 48 files, 0
  failed (the other session's `docs/howdoi/` included); examples 14, 0 failed (outputs equal part T's gate logs, the
  timing lines aside: 366 of 374 lines compared, 7 files byte-identical); **Sphinx 1 warning, in the other session's
  page** `docs/howdoi/index.md:125` (`local id not found in doc 'howdoi/orthogonalize'`). Pages read as rendered
  (the three passages, the code span over a line break renders whole). Built HTML: no deleted name but
  `check_coordinate_scales`' docstring, "the frontend's two ``rescale_coordinates`` functions" (pair-naming prose of
  `prose_edits.md` §3, a literal, no role). Logs `partR_records/gate/`. Sphinx output deleted.
- Sphinx on a copy (`remake.sh` from `b066ec96` with R1 to R12 = `scratch/tree_fromT`, which `diff -r` finds equal to
  the working tree): first run 1 CRITICAL, `CHANGELOG.md` absent (remake.sh archives no top-level file but README,
  pyproject): added from `b066ec96`, rerun.
- `battery.py compare` (working tree, record of `984732a4`): 5,620 cases, 0 differ. `refusals.py`: 151 of 151.
- Sphinx on the copy with `CHANGELOG.md`: 0 warnings. Mutants on a scratch copy equal to the tree: 12 of 12.
  `remake.sh` from `b066ec96` with R1 to R12 reproduces the working tree (`diff -r`).
- The slow tier (`run_gate.sh slow`, serial, 20:24 to 20:53 CT): 81 passed, 28,795 subtests, 0 failed.
- The floor (`tttt`, 3.9.19 / numpy 1.22.4 / jax 0.4.30), each changed test file alone, `test_dispatch` last (20:54 to
  21:27 CT): all passed (`test_dispatch` 114 passed, 1 skipped); `partR_records/floor_logs.tgz`.
- **`K6_partR_HANDOVER.md` written (21:27 CT). Part R done; nothing running; scratch trees deleted.**
- **R13 (after part R's review, its minor; 21:40 CT):** `stepR13_texts_pair_names.py`: `check_coordinate_scales`'
  docstring and `fitting.py`'s `__all__` comment name `probe_` and `apply_rescale_coordinates`. Proven on a copy remade
  from `b066ec96` with R1 to R12 (AST equal but that docstring; doctests 18 passed; the paragraph renders), applied to
  the working tree, `diff -r` equal; `git grep -nw` of the five deleted names under `t3toolbox/`: nothing.
