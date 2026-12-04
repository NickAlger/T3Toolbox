# K5 part R: build notes (the part R implementer, 2026-12-03)

On `k5-wip` at `44642101` (library and tests K4's `614676f9`). Builds part R of `K5_DESIGN_NOTE.md` (revision 1) §7.1
on a scratch copy with parts T and S applied (`TREE=scratchpad/k5_partR_build/tree k5/steps/remake.sh T_... S1 S2
S3_tests`, then `R1 ...`; the copy has its own `git init` so each step's diff can be read). Progress:
`k5/partR_progress.md`.

**Traced:** `UniformTuckerTensorTrain.probe` → `_require_packed` (`uniform_tucker_tensor_train.py:330`) →
`ut3_sampling.ut3_probe` (`:67`, `is_packed`, the engine, `unpack_vectors`) → `sampling_variables` (the tree after S:
`_closure_facts` `:1690`, the ragged entry `:2144-2156`, the uniform entries `d` check `:2157`, `_uniform_index`
`:1660`, `pack_if_ragged` of the sample `:2169`, `_read_setting` `:1102`, `_check_stacks` `:1159`, `_check_y` /
`_check_full_weight` through `_data_space_arrays` `:1241-1330`, `_check_block_weight` `:1332`, `pack_if_ragged` of `y`
and the full weight `:2186-2188`, `_check_held` / `_check_form` `:1414-1460`, the selection `:2205-2212`, the exit
`:2232-2235`); `ut3_probe_corewise_transpose` (`pack_if_ragged` of `c`); `utv_probe` / `utv_probe_transpose`;
`fitting.LeastSquaresOracle.query` → `_y_metric_y_terms` `:419` (`pack_if_ragged` `:484-485`) and `batch._W` `:298`;
`uniform_fitting.pack_batch` / `pack_sample`; `data_preparation.ut3_unscale_coordinates` `:566`;
`jets._read_block_weight` `:332`; `packing._check_against_z` `:870`, `_ragged_refusal_end` `:184`, `_given` `:163`;
`optimizers.py:230, 282, 308` (the translation).

## 1. Can part R be built as written? Yes; what the texts do not give, decided here (none needs a ruling)

- **R-1. Counts.** Prose §0 and the note say "17 public functions" / "16 twins and `ut3_full_sum`"; the modules have
  **19**: `ut3_sampling` 13 (12 twins + `ut3_full_sum`), `utv_sampling` 6. All 19 get T1 (the orchestrator's count).
- **R-2. Texts the prose does not cover, now false, written here:** `packing._check_against_z`'s last sentence
  (`packing.py:902-903`, "The engine states the same rule for itself, in its own words, in `_check_y` and
  `_check_full_weight`") → "The engine calls it too, on both layouts."; `PackedVectors`' docstring
  (`uniform_tucker_tensor_train.py:80-82`, "any finite value ... a non-finite value there is not guarded against": the
  text scan's FINITE line, not in prose §4's list) → the prose §4 phrase; `ut3_probe_corewise_transpose`'s frontend
  sentence is split over `:955-956` ("their padding may hold any / finite value"): replaced as the other four;
  `_check_form`'s and `_uniform_index`'s docstrings (their refusal sentences); `_check_stacks`' docstring sentence
  naming `_check_y`, `_check_full_weight` and `_check_block_weight`.
- **R-3. E7's two endings** are told apart by the expected value: a variable held as one array with an index axis
  (the uniform layout's indexed variables) "its .array is the packed array"; one with no index (`f`, the sums, the
  apply and entries kinds' `z`-type) "an apply or entries c has no mode axis: its .array is not one either".
- **R-4. The engine's adapter over the rule core** is its own five lines (`_check_data_space(setting, value, size_one,
  what)`): `fitting._check_data_space` is the oracle's (fitting imports the engine; the reverse would be a cycle).
- **R-5. `pack_batch`'s `<given>`** for B1: an array is "one array (packed already)", anything else `packing._given`'s
  words; an entries index member is named "the sample".
- **R-6. O2** is the engine's uniform reader called by the oracle with the sample alone (the other arguments `None`),
  as `_require_ragged_engine_sample` is on the ragged layer; O1 is `_y_metric_y_terms`' own container check of `y` and
  the full weight on a uniform frame.
- **R-7. Decision 147's word for R's texts:** the prose §3 "Junk" paragraph's "before the dtype is chosen and anything
  is cast or computed" is kept (true); no text claims selection after the cast would change a value (none does today:
  checked by grep for "decision 43" / "becomes inf" in the library texts).

- **R-8. `jets` is not imported as a module by the engine** (the note's §1 table says it is): `_shape` has a local named
  `jets` (`index, jets, size = _entry(...)`); the engine imports `_read_block_weight` by name beside
  `_lowest_precision_dtype`, as it imported that one, rather than shadow a module in one function.
- **R-9. The pages have no roles** (`docs/glossary.md`, `naming_conventions.md`, `uniform_equivalence_contract.md` use
  plain backticks): the prose's `:py:func:`/`:py:mod:` names are written as backticked names there; the glossary's
  link follows the section's new title (`#the-vector-io-boundary--one-form-per-layer`).
- **R-10. The twins' test keeps its packed rows only**: its ragged-sample rows (part T's list: "become E1's") are the
  rows of `TestTheUniformBackend.test_E1_E2_each_twin_refuses_a_ragged_sample` (every twin, the words and the fix
  named) and its fix runs (`test_E1_the_input_jets`, the twins' packed rows); the mirror's tuple branch of
  `assert_vectors` goes with the mirror. `frame_padded_width`'s test (item 7) is in the same class (F1), with the walk
  in `test_packing.py`.

## 2. The steps (each leaves the tree importable; the refusals before the deletions)

| step | what | expected on part T's left nodes (`k5/partT_LEFT_FOR_PARTS_S_AND_R.txt`) |
|---|---|---|
| R1 | the engine: `_packed_refusal_end` (packing); `frame_padded_width`; the uniform reader (E1 to E5, E8 to E10, E14) before `_read_setting`; the two `pack_if_ragged` lines gone; `_uniform_index` an array only; `_check_form` E6 / E7; E11 to E13's words; D5 (`_check_y`, `_check_full_weight`, `_check_block_weight`, `_data_space_arrays` go; the rule core and `_read_block_weight`); `jets` imported as a module, `ut3_operations` not; the signatures (prose §1) and the engine's texts (prose §3) | red, by their subject: the engine's `test_a_ragged_sample_is_packed_by_the_engine`, the 4 `TestTheUniformEdgeOfOne` rows, `test_a_size_1_C_on_one_supercore` (E11), `test_a_core_axis_of_size_one_raises` (E12), `TestTheUniformTwins` x2 (ragged rows: E1), `test_the_engine_s_rule...` (E3 via the engine where `f` is asked), `test_sampling_graph`/`test_sampling_apply` held (E6), `test_the_table` (D5), `test_a_malformed_sample_raises` (E14) |
| R2 | the twins: `_require_layout` first (T1), no mirror, `Vectors` gone, `ut3_operations` not imported; signatures and texts (prose §1, §2) | as R1 |
| R3 | the rest of the library: `ut3_unscale_coordinates` (S1 to S3, texts, `packing` import); `pack_batch` (B1, B2, `N=None` over the ragged members), `pack_sample` deleted; the oracle (O1, O2), `_W` (W1), texts; `optimizers.py` repointed; the frontend's texts and U6 deleted; `ut3_operations`' four names deleted (no caller left: scanned); the pages (prose §5) | + `test_pack_batch_packs...`, `test_ragged_and_packed`, `TestPackSampleAndData::test_the_forms`, `test_the_re_exports...`, `test_pack_vectors_with_jet_axes`, `test_import_graph`, `test_packed_scales...` (S converted it; R's rows are new) |
| R4 | the tests: each left node converted or replaced as the list says; the new refusal table (`tests/test_ragged_sequences.py::TestTheUniformBackend`), `frame_padded_width`, the walk, the released rows, `ut3_unscale_coordinates`' rows, `pack_batch`'s rows, the import graph | green |

## 3. Found while building

(Filled as steps are built.)
- **F-R1 (for the orchestrator; part S's, not R's). Part S leaves one node red:**
  `tests/test_sampling_variables.py::TestDeclaredJetSizes::test_the_shapes_are_those_of_the_table` calls
  `sv._read_setting('probe', stores, sample, order, ...)` positionally, and S2 inserted `C` as `_read_setting`'s third
  parameter (`IndexError: tuple index out of range`, `sampling_variables.py:1155` on the copy). Measured on the copy
  with T and S only (`git stash` of R1): red. S's light runs did not include that file. The fix is one argument in
  the test (`sv.frame_stack_shape(problem.frame)`), part S's step S3 or a step of its own; R does not touch it.
