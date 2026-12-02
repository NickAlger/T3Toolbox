# K3 part T: progress, file by file (the second part-T implementer, from 2026-12-01)

The work list: `k3/shim_before_report.txt` (222 nodes handing one array to the ragged layer, 30 files). The
conversions are made with the Edit tool directly on `tests/` (each edit's old text must occur exactly once, as
`convert_tests.py` asserts); `git diff 659ceee9 -- tests/` is the record of every pair. `convert_tests.py`'s draft
pairs are not applied. Tags: MADE (made a tuple where made), CALL (`tuple(...)` at the ragged call), IDIOM (an array
operation on the index; read by hand), LEFT (left for part A, with the reason).

Single-file run: `PYTHONPATH=$PWD /home/nick/miniconda3/envs/t3toolbox/bin/python -m pytest tests/<file> -q -p no:cacheprovider`.
Audit: `python3 dev/graded_messages/implementation/k3/conversion_audit.py 659ceee9`.

| file | nodes of the 222 | made / call / idiom | left for part A (reason) | single-file run |
|---|---|---|---|---|
| `test_sampling_definitions.py` | 40 | MADE: the problem's `index` (all its users ragged; `jax_problem` wraps `tuple(jnp.asarray(P.index))`). CALL: `TestDenseFunctions` keeps its array fixture (it does arithmetic, `[:, 0, 0]`, `[i, a, b]`, `.tolist()` on it) and wraps every `dense_entries` / `index_to_one_hot` call, the range-error rows included (their expectation is the same on both libraries). `.tolist()` row unchanged (already a list of `d` nested lists). Audit: 20 lines, all normalized | none | 72 passed, 5,841 subtests (`-n 2`) |
| `test_fitting.py` | 19 | MADE: the derivative fixtures' `index` (`test_derivative_models`, `_setup` of `TestResidualWeighting`) and `first` of `test_derivative_kinds_match_...` (every user ragged: the oracle `np.asarray`s, the harness one-hots). CALL: `x.entries` / `other.entries` / `dd.forward` and the `entries_derivatives` cases where the index also serves a plain-entries batch or the uniform layer (`_uniform_cases`, `test_plain_kinds_match_...`, `test_every_kind_builds_exact`). | the plain-entries batch sites (`_problem`'s sample through `_model`/`_pair` -> `LeastSquaresBatch.check`: all 11 `TestLocalModel` nodes; the `'entries'` rows of `test_plain_kinds_match_...` / `test_every_kind_builds_exact` / `TestUniformLayerLocalModel`; `test_mismatches_are_named_value_errors`' index-rows refusal row): the old `check` refuses a tuple | 43 passed, 238 subtests |
| `backend/test_curvature.py` | 18 | CALL (idiom 1): `_plain_problem`'s index stays an array (it reads `sample.ndim`; `test_uniform_supercores` hands it to the uniform layer); `tuple(sample)` at its 13 ragged calls (`hess`, `one`, `forward`, `_plain_blocksum`'s `one`). MADE: `_deriv_sample`'s `first` and `_plain_fit`'s sample (ragged only). CALL: `test_every_layout_builds_an_exact_model`'s `other.entries` and the along-lines fit | `test_uniform_supercores` (FACE-UNIFORM: a ragged face on a uniform point; its ragged call converted); `test_every_layout_builds_an_exact_model`'s plain `F.fit(_MANIFOLD, 'entries', index, ...)` (the same batch is packed by `F.uniform`/`pack_batch` for the uniform layer: part A's `pack_batch` packs a ragged index, D4) | 76 passed, 668 subtests |
| `backend/test_uniform_curvature.py` | 7 | CALL: `_plain_sample`'s `s` (shared with the uniform twin) at the ragged hessian; MADE: `_kind_setup`'s derivative `first` (only the one-hot harness reads it) | `_kind_setup`'s plain-entries `sample` (one ragged batch, packed by `_uniform_batch` for the uniform model: part A's `pack_batch`, D4): ENGINE-INDEX of `test_every_exact_action_per_element`, `test_garbage_in_the_frame_padding`, `test_shared_uniform_subcase` | 43 passed, 2 skipped (slow tier), 286 subtests |
| `test_sampling_functions.py` | 17 | MADE: `sample_of`'s index (every caller ragged; the dense oracle `dense_entries` takes the tuple; `test_a_call_with_neither_names_the_missing_direction`'s refusal raises before the index is read, its expectation the same). CALL: `jet_sample` (shared with the uniform twins) wrapped `tuple(...)` where four ragged-only tests take it, and `base = tuple(s)` in the two twin tests (the uniform twin keeps `s`) | none | 22 passed, 318 subtests |
| `test_uniform_probing.py` | 14 | CALL: `_index` (shared) stays an array; `tuple(index)` at the ragged calls (`leaf.entries`, `x.entries_corewise_transpose`, `tv_entries_transpose`, `t3_entries_corewise_transpose`) and at every `_derivative_data` call of the entries kind, uniform object or ragged (the harness reads the index only through `jets.index_to_one_hot`, a ragged-layer function) | the ONE-HOT records of uniform-only calls (`v.entries(index)` on a `UT3Tangent`, ...) are the library's own array (`sampling_steps.w_one_hot_step` -> `index_to_one_hot`): part A's (to be confirmed by the after-shim) | 35 passed, 418 subtests |
| `test_dispatch.py` | 13 | MADE: `test_float32_in_float32_out`, `test_every_two_hole_is_the_jvp_...`, `test_jit_derivative_kind_two_holes`' `entries_derivatives` (all closed over, not traced). CALL: `test_jit_the_sampling_functions`' two eager ragged calls. IDIOM: `test_jit_dense_sampling_functions` (`first = tuple(index)`, `jfirst = tuple(jnp.asarray(first))`: the dense function takes a traced tuple), `test_jit_input_jet_helpers`' eager `on_numpy` | every `jit` of a ragged path given a TRACED tuple index: on the old library the engine and `index_to_one_hot` convert the members with numpy (`TracerArrayConversionError`, measured: 11 red, reverted): `test_jit_the_sampling_functions` (its 6 jitted ragged entries lambdas), `test_jit_sampling_variables_the_entries_kind`, `test_jit_input_jet_helpers` (the jitted / eager-jax one-hot rows), `test_jit_plain_kind_two_holes` (`tuple(s)` inside the trace unstacks), `test_jit_uniform_derivatives`; the frontend under `jit` (`test_jit_tucker_tensor_train`, `test_jit_tangent`: `_as_index`'s `np.asarray`); `test_jit_fitting`, `test_the_checkers_run_under_jit` (the batch's check). Part A's D14 (members read with `jnp` when traced) makes them convertible | first run 11 failed (the traced tuples above); after the revert the 9 touched tests: 9 passed, 135 subtests |
| `test_frontend_sampling.py` | 8 | `convert_tests.py`'s draft CALL pairs, checked: the ragged tests take `tuple(sample_of(...))`; `test_the_uniform_classes` and `test_unsummed_...` wrap the ragged calls (the uniform side keeps the array); `test_entries_takes_no_order_and_converts_a_nested_list`: the ragged rows compare the nested list with `tuple(idx)` (the uniform rows keep `idx`) | `test_a_malformed_sample_raises` (refusal rows, EXPECT) | test_frontend_sampling: 12 passed, 142 subtests passed |
| `test_tucker_tensor_train.py` | 7 | MADE: `test_entries_ambient_transpose`, `test_entries_corewise_transpose`, `test_derivative_methods`, `test_corewise_derivative_transpose_nontrivial_boundary`. CALL: `test_entries` (the dense helper slices `ind[:, ii]`), `TestEntriesIndexSemantics` (`xd[tuple(idx)]` and `idx % ...` on the array). IDIOM: `tuple(idx % ... if idx.ndim > 1 else idx % ...)` | none | test_tucker_tensor_train: 81 passed, 24225 subtests passed |
| `test_least_squares_oracle.py` | 8 | CALL: `data_of`'s `target.entries(tuple(sample))` | the batch fixture's sample (one `jet_sample` serves `check`, `take`, `pack_batch` and the query): all 8 nodes keep ENGINE-INDEX / BATCH-CHECK through the batch | test_least_squares_oracle: 19 passed, 293 subtests passed |
| `test_sampling_entries.py` | 7 | through the definitions' Problem (MADE there). IDIOM: `tuple(np.asarray(problem.index).astype(index_dtype))`; `bad = np.array(problem.index)` edited, given as `tuple(bad)` | none | test_sampling_entries: 12 passed, 721 subtests passed |
| `test_oracle_data_space.py` | 7 | CALL: `Fixture.data`'s `target.entries(tuple(sample))` | the batch fixture (check, take, query): all 7 nodes; `TestTheOraclesOwnSums` (a mode-leading probe object, EXPECT) | test_oracle_data_space: 15 passed, 349 subtests passed |
| `test_engine_data_space.py` | 7 | MADE: `sample_of`; IDIOM: `tuple(take(sample, 1))` (`np.take` on the stacked index) | the y / full-weight rows of `test_other_forms_raise` whose type changes are part A's (EXPECT; its index converted) | test_engine_data_space: 16 passed, 406 subtests passed |
| `test_sampling_uniform.py` | 5 | CALL: `self.ragged_sample = tuple(self.index)` (the uniform `sample` keeps the array); `test_out_of_range_...`'s ragged call; the reference `index_to_one_hot(tuple(case.index), N)` | `test_the_index_has_one_row_per_mode_on_both_layouts` (the ragged row's regex changes, EXPECT); ONE-HOT of the uniform engine's own `w_one_hot_step` | test_sampling_uniform: 15 passed, 2619 subtests passed |
| `test_oracle_sweep.py` (`oracle_sweeps/`) | 5 | `o1_ragged`: `tuple(rand_index(...))` (MADE at the call of the shared maker); `o1_uniform`: CALL at the ragged and `_derivative_data` calls; `sweep_models.make_sample`: `entries_derivatives` returns `(tuple(index), pp)` | the plain-entries `make_sample` index (model and optimizer factories build a batch; ragged and uniform): `TestExactHessianOracleSweep`, `TestO2*` keep BATCH-CHECK / ENGINE-INDEX; `TestO2OptimizerOracleSweep::test_pairwise_subset`'s ONE-HOT is the translation's own | test_oracle_sweep: 5 passed, 2 skipped, 1 warning, 12790 subtests passed |
| `test_optimizers_frontend.py` | 5 | MADE: `_exact_derivative_problem`'s `first`; CALL: `target.entries(tuple(sample))`, the reference `index_to_one_hot(tuple(s[0]), shape)` | `TestFrontendExactNewtonPlainKinds::test_entries` (the batch); `TestTheTranslation` (the 2026.5.0 call form is the subject: its array is the translation's input; ONE-HOT is the library's own) | test_optimizers_frontend: 67 passed, 153 subtests passed |
| `test_sampling_stacks.py` | 4 | CALL (idiom 1: `flat` reshapes, the per-sample slice `[(slice(None),) + w]`): `tuple(...)` at `run`, `oracle`; IDIOM: `tuple(case.sample.astype(...))`, `index_to_one_hot(tuple(case.sample), N)` | none | test_sampling_stacks: 11 passed, 2519 subtests passed |
| `test_manifold.py` | 4 | MADE: three fixtures; CALL: `test_tangent_entries` (`idx[0, w]`, `int(idx[0])` on the array) | none | test_manifold: 57 passed, 166 subtests passed |
| `test_sampling_typed.py`, `test_transposes_typed.py`, `test_type_laws.py` | 3 + 2 + 1 | MADE: the classes' `sample` (the law helper `np.asarray`s); `test_type_laws`' index | `test_sampling_typed::TestTheOracle`, `test_transposes_typed::TestTheGradientOfAWeightedFit` (the sample reaches the batch's `take`; the second's frontend calls read `drawn.sample`, the library's own) | test_sampling_typed: 14 passed, 559 subtests passed; test_transposes_typed: 5 passed, 150 subtests passed; test_type_laws: 10 passed, 49 subtests passed |
| `test_jax_absent.py` (STRING) | 3 | script 1: MADE (`sdef`, `dense_entries`); script 2: the reference `index_to_one_hot(tuple(index), shape)`; script 3: MADE | script 2's old checkers and `LeastSquaresBatch.check` (part A deletes / rebuilds them) | test_jax_absent: 5 passed |
| `test_block_sums.py` | 3 | CALL: `sdef.z` and the engine calls (`tuple(sample)`, `tuple(sub_sample)`); `sample_of` stays an array (batch, `take`, `np.asarray(sample)[:, indices]`) | the batch lines (`LeastSquaresBatch(...)` query, `take`) | test_block_sums: 4 passed, 225 subtests passed |
| `test_jets.py` | 4 | none | all 4 (`TestCheckers`: the old checkers, deleted by part A with their rows mapped to `test_packing`) | n/a |
| `backend/test_optimizers.py` | 3 | MADE: `_fit_and_dense`'s `np.unravel_index(...)` (a tuple; `T[tuple(sample)]` unchanged), `test_derivative_data`'s index | `test_a_query_given_the_models_held_runs_no_plain_sweep` (its index serves the ragged fit and `F.uniform`'s `pack_batch`: part A's D4) | backend/test_optimizers: 76 passed, 1 skipped, 358 subtests passed |
| `backend/test_uniform_fitting.py` | 2 | CALL: the `entries_derivatives` case `(tuple(idx), pp)` | `test_plain_kinds_match_ragged` (the plain-entries case, ragged and packed by `pack_batch`) | backend/test_uniform_fitting: 19 passed, 16 subtests passed |
| `backend/test_optimizer_display.py` | 2 | MADE: `_entries_batch`'s index (the frontend data and an unchecked ragged batch) | none expected | backend/test_optimizer_display: 45 passed, 77 subtests passed |
| `test_packing.py` | 2 | CALL: the rule table's engine call `tuple(sample)` (the checkers already take `ragged`); `x.entries((1, 2, 3))` (read by hand: the literal tuple, as line 502 beside it) | none | test_packing: 40 passed, 533 subtests passed |
| `test_sampling_graph.py` | 1 | through the definitions' Problem (MADE there); the `order=(1,)` refusal raises before the index is read | none | test_sampling_graph: 26 passed, 737 subtests passed |
| `test_data_preparation.py` | 1 | none | `test_the_block_norms_have_the_block_shape` (the batch's check) | n/a |
| importers of `test_sampling_definitions` not on the list (`test_sampling_apply`, `_corewise`, `_variables`, `_identities`) | 0 | they receive the Problem's tuple through `problem.sample('entries', ...)` / `problem.index` | none | test_sampling_apply: 13 passed, 3990 subtests passed; test_sampling_corewise: 8 passed, 2160 subtests passed; test_sampling_variables: 15 passed, 2349 subtests passed; test_sampling_identities: 9 passed, 322 subtests passed |

## Status when the second part-T implementer stopped (2026-12-01/02, asked to hand back)

- **Every file of the work list is converted or recorded as left;** each touched file passed alone on the unchanged library
  (results in the table). The audit over all changed files (`conversion_audit.py 659ceee9`): 96 functions, 139 lines
  normalized, 7 unnormalized (each a dropped `axis=0` of an `np.stack` now a `tuple(...)`, or
  `bad = np.array(problem.index)` for `problem.index.copy()`), no DECREASE / RAISES / REMOVED.
- **Finding (contradicts the design's §7.1 premise in one respect):** under `jax.jit`, today's ragged ENGINE and
  `index_to_one_hot` do not take a TRACED tuple index (`TracerArrayConversionError`: the members are converted with
  numpy), nor does the frontend (`_as_index`). So every jit test of an entries path with a traced index is part A's
  (D14 makes it convertible). Measured: test_dispatch's first converted run, 11 red; reverted.
- **Not done:** the full `-v` suite on the working tree (started, then stopped at the hand-back), its tally against
  `k2/k2_suite_v.log.gz` (`k1/tally.py --part=k2`), the shim run on the converted tree (the scratch tree is prepared:
  `scratchpad/k3_partT/shim/`, instrumented, tests copied after the last edit; run with `K3_SHIM_LOG=...` at `-n 2`,
  then `index_shim.py --report`), the floor (`tttt`) run of the converted files, and `K3_partT_HANDOVER.md`.

## The third part-T implementer (closing: evidence and handover; from 2026-12-01 20:51 CT)

- **Suite on the working tree** (the orchestrator's run, pid 153166, 20:51 to 21:30): `1939 passed, 5 skipped, 1 xfailed,
  1 warning, 91159 subtests passed` (38:53). Kept as `k3/partT_suite_v.log.gz`. **Tally against `k2/k2_suite_v.log.gz`
  (`k1/tally.py --part=k2`): 1,945 nodes each, `0 nodes differ`** (every node present, same outcome, same subtest count).
- **Audit rerun** (`conversion_audit.py 659ceee9`): exit 0; 96 functions, 139 normalized, 7 unnormalized (the six
  `np.stack([...], axis=0)` -> `tuple(...)` and `bad = np.array(problem.index)`), no DECREASE / RAISES / REMOVED.
- **Diff read whole:** no change made to the tests (decision: the `tuple(...)` the conversion puts on a generic sample
  also turns a list of probe/apply vectors into a tuple in `test_frontend_sampling` and `test_sampling_functions`;
  kept, every reader of the ragged layer takes `(tuple, list)` alike; recorded in the handover).
- **Shim run on the converted tree:** started 21:31 at `-n 2` in `scratchpad/k3_partT/shim/` (tests identical to the
  working tree's, `diff -rq`), log `shim_after.log`, `-v` log `shim_after_v.log`, `shim_after.done` when over.
- Then: the report, the floor (`tttt`), the handover `K3_partT_HANDOVER.md`.
- **Shim run done** (21:31 to 22:08): `2 failed, 1937 passed` (the two failures: the instrumentation's own, as before);
  619 TOUCH, every one of the 1,945 nodes run; 84 nodes still hand one array to the ragged layer, **4 UNIFORM-TUPLE**.
  Read node by node: two are tests' own nested lists given to the uniform frontend on purpose
  (`test_frontend_sampling::...converts_a_nested_list`, `test_uniform_tucker_tensor_train::test_entries`, an
  unchanged file); **two were conversion errors**: `test_sampling_typed` `sample()` and `test_transposes_typed`
  `sample()` (MADE) feed tables of ragged AND uniform functions. **Fixed:** in `test_the_input_law_on_all_36` and
  `test_all_42` the uniform rows (`name.startswith(('u', 'U'))`) get `np.stack(s)`, the very array of before.
  **Also missed by the conversion:** `test_uniform_probing.TestUT3DerivativeHardening` (4 nodes) handed its own array
  to `index_to_one_hot` through `_derivative_data`: `tuple(index)` at its 7 entries calls. Each of the 3 files rerun
  alone (`-n 2`, tally against k2: 0 differ) and in the shim tree (no UNIFORM-TUPLE, no ONE-HOT left there).
  Audit after: 102 functions, 145 normalized, 11 unnormalized, exit 0 (`k3/partT_audit.txt`).
- **Floor running** (`scratchpad/k3_partT/floor.sh`, serial, `tttt`), summary in `floor_summary.txt`; then the
  importers of `test_sampling_definitions`; then the full suite once more (test files changed after the 20:51 run).
- 22:20: the left list is `k3/partT_LEFT_FOR_PART_A.txt` (81 nodes, classes A to H and U; the class-A and H records
  checked by caller; 2 batch nodes found by a BATCH-ARRAY record on the 144 nodes that left the shim's list). Shim
  report and records kept (`partT_shim_after_report.txt`, `partT_shim_records.log.gz`); the shim tree deleted. The
  handover `K3_partT_HANDOVER.md` is written but for the floor (§3.5) and the final suite (§3.1).
- **Closed (23:42 CT).** Floor (`tttt`, serial): all 27 converted modules and the 5 importers of the dense reference
  green. The suite once more after the last test edit (23:05 to 23:40): `1939 passed, 5 skipped, 1 xfailed, 91159
  subtests passed`, tally against k2 `0 nodes differ` (`k3/partT_final_suite_v.log.gz`). Handover:
  `K3_partT_HANDOVER.md`. Nothing running; the shim tree and the large scratch logs deleted.
