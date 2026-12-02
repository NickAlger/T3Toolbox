# K3 part A: the plan of the build

Part A's implementer, 2026-12-01 night, on `f5ba7b30` (library = `569baaa6`). **Revision 3** (after
`K3_partA_TEXTS_REVIEW_r1.md`, decision 102 and the orchestrator's note on part T's finding; answers in
`K3_partA_TEXTS_RESPONSE_r1.md`). The design is `K3_DESIGN_NOTE.md` revision 3; the texts `k3/prose_edits.md`
revision 3 (§0 the refusals, §1 to §6 the texts in full, §7 corrections). Part A starts when part T is committed on
`k3-wip`; its inputs from part T are `K3_partT_HANDOVER.md` (the nodes it leaves, by class; `k3/partT_progress.md`)
and its `-v` log, the reference of the tally. Nothing here is built.

## 1. The order: the callers first, the refusers last; and what each step can turn green

**Part T's correction of a premise (note §7.1):** today's library does not take a tuple index everywhere but the
batch's `check` and `take`. Under `jax.jit` a traced tuple index fails with `TracerArrayConversionError` in the ragged
engine (its `np.shape` of the sample and its numpy conversion of the members), in `index_to_one_hot` (numpy
conversion) and in the frontend's `_as_index` (`np.asarray`). So a `jit` row of an entries path with a traced index
becomes convertible only once the engine and `index_to_one_hot` read the members through the reader (D14, D23: a
traced member is read with `jnp`), and the frontend no longer calls `_as_index`. Eleven conversions of
`tests/test_dispatch.py` were reverted by part T for this reason; they are part A's, in step 4.

The first builder's order (packing, engine, faces, batch, frontend) turns the frontend red from its second step. The
order below moves the callers first, which the unchanged refusers accept eagerly, and puts the refusers last. Each step
leaves the tree importable; each ends with a targeted run whose red is recorded, never predicted, and compared with
the step's expected state.

1. **The texts reviewed**; the rulings (decision 102: P1 to P3 yes; S4 to S6 ruled).
2. **`packing`, refusing nothing new:** the reader's own guard (R0), its return (S2, D23: `_index_member` returns the
   member as one array, `_require_index_members` the tuple of them; `check_index`, `_check_data`, `pack_index` brought
   to it), its docstrings and the exact type (prose §3, §5.4 (c)); B3 in `_index_member`; `check_vectors` reading the
   form first (S1) with C1's and C2's `unpack_vectors` clause; `pack_index` stacking the returned members (P3); the
   D12 sentences. *Expected:* `tests/test_packing.py` green (K2's regexes match the words before the clause).
3. **The callers onto the new forms:** the ragged frontend (`packing.check_vectors` / `check_index`, no `_as_index`,
   signatures and `Raises`: §1, §3, §5.9, §5.10); the uniform `_check_sample` (D6, §5.11); the batch (`check`
   three-way, `_w_axes`, `_W` and `take` through the reader, B0, the fields and `__init__` of D9 with `import
   numbers`: §3, §4, §5.7); `pack_batch` and `pack_sample` (`pack_index`, §5.8); `_is_packed` (§5.12); the translation
   (`tuple(index)`, §5.13); the example, the quickstart line, the README's line, the two page lines (§6). The callers'
   own refusals land here (the frontend's `check_index` refuses an array index, C3; the batch's `check` a packed probe
   `y`, C2); the engine and the dense functions refuse nothing new yet. *Conversions that become possible here:* every
   index that reaches the batch's `check` or `take` (`test_fitting`'s `TestLocalModel` and plain-entries rows, the
   batch fixtures of `test_least_squares_oracle` and `test_oracle_data_space`, `test_sampling_typed::TestTheOracle`,
   `test_transposes_typed::TestTheGradientOfAWeightedFit`, `test_block_sums`' batch lines, `test_data_preparation`,
   `test_optimizers_frontend::test_entries`, the O2 and exact-Hessian sweeps), and the plain-entries batches shared with
   the uniform layer through `pack_batch` (`test_curvature`, `test_uniform_curvature`, `test_optimizers`,
   `test_uniform_fitting`): eagerly, these run on the unchanged engine. *Expected red after the run:* the `jit` rows of
   an entries path with a traced tuple index (the old engine), the refusal rows whose exception changes in step 4,
   `TestCheckers`; nothing else.
4. **The refusers:** the engine (`_require_layout`; the ragged entry E1, E2, E4, then the count E3, then the reader,
   whose return the engine keeps as a tuple, D2, D23; `_read_setting` off `sample[0]`; `_data_space_arrays` E4b;
   `_check_form` E5; `_uniform_index`'s dtype, R1u; §5.1); `w_one_hot_step` (D22, §5.2; `sampling_steps` imports
   `packing`); `index_to_one_hot` (A1, A4, the reader; §2, §5.3 (e)); `_check_against_z` (K1, K2, §5.4 (d)); the 18
   faces calling `_require_layout`, each with its `See Also` (§5.6 (a')); the ambient transposes and the dense functions
   (A1, A2, A3, A5, A6; §5.5, §5.6); the reference (A1, A2, A7, A8, D1, D2, D2b, D3; §5.14); the signatures of prose §3
   with `import numbers` where missing. *Conversions that become possible here:* the `jit` nodes with a traced index
   (the eleven of `test_dispatch.py` and the others in part T's list), the refusal rows and the rows whose exception
   changes, `test_uniform_supercores` (a ragged function on a uniform point: its twin, or a refusal row),
   `TestTheTranslation`'s rows (the 2026.5.0 call form is its subject; checked, not converted). *Expected red after the
   run, before the conversions:* exactly those nodes and §0's rows.
5. **The old checkers deleted** (§5.3), with `test_jets::TestCheckers`' four tests (each row beside its `test_packing`
   twin by K2's mapping, rerun) and the two scan tests' allowance moved (D12); then `k3/k3_sites.py` (family OLD) and
   §5.15's grep.
6. **The new tests** (§2), then a targeted run of every touched test file. *Expected:* green.
7. **The gate and the evidence** (§4).

### 1a. Step 3's expected state, by node (M-2 of the texts' sign-off; the builder, 2026-12-02)

Step 3's claim is checked node by node against a full `-v` run (a few files cannot show "nothing else"); the run waits
for the machine. The form part T leaves each class in (`k3/partT_progress.md`, column "left for part A"): the batch
paths keep the `(d,)+W` array index (the old `check` refused a tuple); the refusal rows and the rows whose exception
changes keep their old expectation; the `jit` rows of `tests/test_dispatch.py` keep the array (reverted). So after
step 3's library edits, **before its conversions**, red is exactly:

- **The checker scans:** `test_packing::TestTheModule::test_no_backend_module_but_packing_names_its_checkers` and
  `test_jets::TestCheckers::test_no_backend_module_calls_a_checker` (the batch's `check` now calls `packing`'s
  checkers: D12's allowance moves in step 5).
- **The batch paths** (an array index or a mode-leading probe full weight reaching `LeastSquaresBatch.check`, now
  `TypeError` C3 / C2): measured on the scratch copy `test_least_squares_oracle::TestTheBatch::test_check`,
  `test_data_preparation::TestEqualizing::test_the_block_norms_have_the_block_shape`, `test_oracle_data_space`
  (10: `TestCheckBatch`), `test_transposes_typed::TestTheGradientOfAWeightedFit::test_every_kind`, and
  `test_jets::TestCheckers`' batch-check tests (deleted in step 5); by part T's list also `test_fitting`
  (`TestLocalModel`, 11; the entries rows of `test_plain_kinds_match_*`, `test_every_kind_builds_exact`,
  `TestUniformLayerLocalModel`, `test_mismatches_are_named_value_errors`), `test_optimizers_frontend::
  TestFrontendExactNewtonPlainKinds::test_entries`, `test_sampling_typed::TestTheOracle` (green on the copy: its
  sample reaches `take`, which takes the tuple), the O2 and exact-Hessian sweeps, `test_curvature::
  test_every_layout_builds_an_exact_model`, `test_uniform_curvature`, `test_optimizers::test_a_query_given_the_
  models_held_runs_no_plain_sweep`, `test_uniform_fitting::test_plain_kinds_match_ragged`.
- **The frontend's refusal rows** whose exception becomes C3's `TypeError` in step 3:
  `test_frontend_sampling::TestTheChecks::test_a_malformed_sample_raises` (measured, 12 subtests).
- **The `jit` rows of an entries frontend path with a traced array index** (`tests/test_dispatch.py`, the eleven
  part T reverted, where they pass an array to a frontend method): red from step 3 (C3), convertible only in step 4.
- Everything else green. The conversions of step 3 then turn the batch paths green; the rest wait for steps 4 and 5.

### 1b. Steps 4 and 5: the state by node (the second builder, 2026-12-02; single-file runs on the scratch copy)

**After step 4's library edits, before its conversions**, red by node in the files run (logs
`scratchpad/k3_partA_build/logs/`; each red caused by a row of prose §0, none by R1u):

- `test_sampling_uniform::TestTheIndex::test_the_index_has_one_row_per_mode_on_both_layouts` (3 ragged subtests; E1).
- `test_uniform_probing::TestUT3DerivativeHardening` (15 subtests of `test_forward_garbage_robust`,
  `test_transpose_exact_masks`, `test_transpose_garbage_robust`, `test_corewise_garbage_robust`; A1 in the harness
  `tests/_derivative_data._jet`).
- `backend/test_uniform_fitting::TestUniformProblem::test_plain_kinds_match_ragged` (2 entries subtests; E1, a step-3
  batch path) and `backend/test_uniform_curvature::TestUniformPlainKindsExactLocalModel` (18 entries subtests of
  `test_every_exact_action_per_element`, `test_garbage_in_the_frame_padding`, `test_shared_uniform_subcase`; E1, the
  plain-entries index of `_kind_setup`, a step-3 batch path).
- `test_frontend_sampling::TestTheChecks::test_a_malformed_sample_raises` (12; C3, from step 3).
- `test_sampling_definitions`: the five P1 subtests of `TestTheTwoWeights` (A7, A8) and
  `TestStructure::test_the_module_calls_nothing_of_the_library_but_the_dense_functions` (fixed in `step4.py`: the
  reference no longer uses `common.is_ndarray`).
- `test_engine_data_space::TestTheCheck::test_other_forms_raise` (6: E4b x4, E4 x2).
- `test_oracle_data_space::TestTheOraclesOwnSums::test_the_engine_s_rule_when_the_engine_is_not_asked` (2; K1, E4).
- `test_sampling_graph::TestChecks::test_a_held_variable_of_a_wrong_form_raises` ('one array, not a tuple'; E5 on a
  held `mu`: **not converted, a finding**, the message's words; see the carry-over).
- `test_packing::TestTheModule::test_no_backend_module_but_packing_names_its_checkers` (fitting.py; step 5).
- Not yet run after step 4 (each needs its own run): `test_dispatch` (the eleven `jit` nodes), `backend/test_curvature`
  (`test_uniform_supercores`, L1), `test_optimizers_frontend` (`TestTheTranslation`), `test_fitting`,
  `backend/test_optimizers`, the oracle sweeps, `test_sampling_functions`, `test_sampling_stacks`,
  `test_sampling_entries`, `test_tucker_tensor_train`, `test_manifold`, `test_sampling_typed`, `test_transposes_typed`,
  `test_block_sums`, `test_least_squares_oracle`, `test_data_preparation`, `test_type_laws`,
  `backend/test_optimizer_display`, `test_sampling_apply`, `_corewise`, `_variables`, `_identities`.

**Converted** (`step3_tests.py`: the two step-3 batch paths above; `step4_tests.py`: `_derivative_data._jet`,
`TestTheIndex`, the 12 frontend subtests, the five P1 subtests, `test_other_forms_raise`, `TestTheOraclesOwnSums`).
**Step 5** (`step5.py`): `jets`' four checkers, their `__all__` entries and texts deleted; `test_jets::TestCheckers`'
13 tests of the old checkers deleted (the two that are not, `test_the_validators_of_pp_are_gone` and
`test_every_public_function_has_a_doctest`, kept in a class renamed `TestTheModule`: two node renames for the tally);
`test_packing`'s scan carries the allowance for `LeastSquaresBatch.check` and the no-`check`-call assertion;
`test_jax_absent`'s script 2 onto `packing`'s checkers with a tuple index. On a copy with steps 2 to 5:
`test_jets` 24 passed, `test_packing` 40, `test_jax_absent` 5, `test_frontend_sampling` 12, `test_sampling_uniform` 15;
§5.15's grep finds no name of a deleted checker in `t3toolbox/`, `docs/`, `examples/`, `README.md` (false hits only:
`fitting.check`'s local `check_data`, the uniform frontend's `_check_sample`).

## 2. The new tests, and what each is checked against (never the engine against itself)

The note's §5.1 table stands. Oracles: index loops written in the test; `x.to_dense()[idx]` and numpy's own
indexing; the dense reference (its own statement of the rule, independent of `packing`); the apply kind at one-hot
vectors built by `np.eye(N_i)[idx[i]]` in the test; written-out tables of (input, exception, words).

| test | establishes | against |
|---|---|---|
| the note's §5.1 rows | as there | as there |
| the count, every path (decision 100) | `()`, `[]`, `d - 1`, `d + 1` members through `t3_entries`, a corewise transpose, `tv_entries_transpose`, `dense_entries` (only `0` and `T.ndim + 1`: `d - 1` is a stack, D21), the ambient transpose, `index_to_one_hot`, the reference, `check_index` and `x.entries`: `ValueError` with the row's words (E3, A4, A5, A6, D3, R0); the batch's `n_measurements` of `()` (R0) | a written-out table, `k3/attackA.py`'s cases |
| F2 | the ambient transpose with `d + 1` members refused (was silently dropped) and with `d - 1` refused (was `IndexError`) | the table |
| R3 on every path (S2) | a member numpy cannot read as one array (`[[1, 2], [3]]`) through `t3_entries`, `dense_entries`, `index_to_one_hot`, the ambient transpose and the batch: R3's words with each prefix; through the reference: D2b's | the table |
| R1u (S4) | a bool and a float `(d,)+W` index through `ut3_entries`, `ux.entries`, and a uniform entries fit through `prepare_batch` and the oracle (the reviewer's case): each refused; under `jit` too | the table |
| `take` under `jit` (round 2, minor 1) | a ragged entries batch with list members: `jax.jit(lambda b, i: b.take(i).sample)` equals the eager `take`, member by member; `n_measurements` under `jit` | the eager draw written as `np.ravel` and fancy indexing in the test |
| the faces' `See Also` (S6) | each of the 18 faces names its twin, derived as `'u' + face` and looked up in the two modules' `__all__`, in its parsed `See Also` section | the two `__all__` |
| the uniform frontend until K4 | `ux.entries` given a tuple, a list of lists, a `(d,)+W` array, `()` and a 0-d array: the first three equal `x.to_dense()[idx]`, the last two a `ValueError` and a `TypeError` (D6) | `x.to_dense()`; the table |
| `(True, 0, 1)` | refused at the frontend and the backend (R1); recorded for P19 (§3.12) | the table |
| P1 | the reference refuses a probe `y` or full weight given as one array (A7) and an apply or entries `y` given as a tuple (A8) | the table |
| P2 | `n_measurements` and `take` of a batch whose sample is `None`, a generator or a dict: `TypeError` (B0) | the table |
| P3 | `jax.jit(pack_index)` on list members equals `np.stack` of them | `np.stack` in the test |
| the old call form | an entries and an entries_derivatives sample given as an array, a nested list, a list of `d` ints and a tuple, ragged and uniform `x0`: the numbers of the array form | the numbers of the array form on the tree before K3, pinned with `TestTheTranslation`'s tolerance (the test runs on both CI legs; bitwise is the battery's, in one environment; M12) |

## 3. The conversions part T leaves (by class; the nodes in its handover and `k3/partT_progress.md`)

Placed in the step where each becomes possible (§1): batch paths and shared `pack_batch` batches in step 3; the
`jit` nodes, the refusal rows, the rows whose exception changes, `test_uniform_supercores`, `TestTheTranslation` in
step 4; `TestCheckers` in step 5. Each conversion is a pasted (before, after) pair in `k3/convert_tests.py`, tagged
MADE, CALL, IDIOM, EXPECT or STRING, audited by `k3/conversion_audit.py` as part T's were.

- **Rows whose exception type changes** (EXPECT): an array index refused (`TypeError`: C3, E1, A1); `ValueError` to
  `TypeError` for E4b, E5, K1, K2, A8; `test_engine_data_space.TestTheCheck.test_other_forms_raise`'s rows split by
  exception; `test_oracle_data_space.TestTheOraclesOwnSums`' mode-leading probe `y` (accepted, then refused);
  `test_sampling_graph`'s held variable (E5); P1's five subtests of `test_sampling_definitions.py` (measured by the
  reviewer: `TestTheTwoWeights.test_a_weight_of_another_form_raises`, probe "one per mode, (d,) + (1,) + ..." and "a
  mode axis of 1", apply and entries "a tuple"; `test_data_of_another_form_raises`, probe "a mode axis of 1"; the two
  "a mode axis of 1" rows become container rows, the count rule staying covered by "d - 1 arrays"). Each listed in the
  handover as a change of behaviour, not a weakening.
- **Tests of the array form** (whose subject was the `(d,)+W` array): two rows, the refusal and the same assertion on
  `tuple(array)`.
- **The mixed-form batch of the exact-Hessian sweep** (a packed full weight beside a ragged sample): the weight given
  ragged.
- **The library's own arrays** (the translation's `index_to_one_hot(main, shape)`: three nodes of the shim's green
  list): fixed by step 3, no test change; checked by the node list.

## 4. The evidence at the end

- **The gate** (`run_gate.sh --detach -n 2`, waited on): the suite `-v` gzipped into `k3/`, the module doctests, the
  quickstart, every page one by one, the 14 examples (each's printed numbers diffed against the tree before K3's, the
  wall times excepted), Sphinx with `-W`; then, **serially and alone, the slow tier** (K3 reaches the translation and
  the entries fits). Memory read at each step.
- **The tally** against part T's `-v` log (`k1/tally.py --part=k3`, a renames table for the moved and deleted tests):
  every node that appears, disappears or changes its subtest count named, with its class of §3.
- **The refusal table run row by row:** `k3/partA_refusals.py` (to write) calls each row of prose §0 on the built
  tree, numpy and jax, and asserts the exception type and the words before the message's first `;`; then the
  reviewer's `k3_refusals.py --mode k3 --jax`.
- **What K3 claims not to change:** `k3/partA_battery.py` extended (jax; the frontend methods; the probe and apply
  outputs at every public name, both call types, `K`, `C`, both values of `sum_over_samples`; the old-form fits) on the
  tree before K3 and the build, **bitwise**; the messages of the refusals that stay, word for word, by K2's
  `k2/message_witness.py` on both trees.
- **The public surface** (`k2/surface.py` on `569baaa6` and the build, `--diff`): exactly the index annotations,
  `index_to_one_hot`'s, the engine's `sample`, the deletions of `jets.check_sample` and `check_data`, and the changed
  first lines of docstrings.
- **The signatures** of prose §3 against the built files: `k3/partA_sigs.py` run on the tree before K3 reproduces the
  built index blocks line for line.
- **The import graph:** the new edges `sampling_steps -> packing`, `entries -> packing`; no ragged module importing a
  uniform one; the reference importing nothing new (its pin).
- **The floor** (`tttt`) on the new and changed test files and the touched modules' doctests.
- **Mutations** in a scratch copy (`python -B`), each killed by a named test: the note's §5.3 table; the count check
  removed in the engine, `index_to_one_hot`, `dense_entries`, the ambient transpose and the reference; R0's guard
  removed; a member converted before the reader (R3's rows); `_uniform_index`'s dtype check removed (R1u's rows);
  `take` reading members with numpy only (the `jit` row); B0 and A7 removed; a face's `See Also` naming another twin;
  `w_one_hot_step` stacking the ragged tuple with `np.stack` (the `jit` row with `'w'` wanted).
- **The scans:** `k3/k3_sites.py` on the built tree (no ARRAY index site on the ragged layer in the library, the tests,
  the doctests, the pages, the examples or `README.md`; no OLD site outside `packing` and the uniform frontend);
  §5.15's grep.
- **The `typ.Any`s** on the signatures part A touched (`k1/any_table.py --base 569baaa6`): removed and left, each with
  its reason (note §10).

## 5. Where I stop and tell the orchestrator

Anything red after a step that is not in its expected state (§1) or one of §0's rows (in particular a node that hands
the uniform engine a non-integer index, which R1u now refuses: the scan found none, the run is the measurement); a
battery record that is not bitwise; a test that can pass only weakened; a released behaviour beyond the note's §3.12;
a conversion that is not a container change where §3 says it is; a `jit` failure in the slow tier; a text of prose
§5 that does not fit the code as built (a change after the review goes back to the reviewer).
