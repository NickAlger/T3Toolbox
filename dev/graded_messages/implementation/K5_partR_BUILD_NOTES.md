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

## 4. The closer's reading (the part R closer, 2026-12-04; job 1 on a scratch copy, nothing on the working tree)

Scratch `scratchpad/k5_partR_close/` (`treeS` = `BASE=31bd509d remake.sh S1 S2 S3_tests`, identical to the working
tree; `tree` = + `R1 R2 R3 R4 R5_tests R6 R7 R8_item5`). Progress: `k5/partR_progress.md`, "The closer".

**Part S's final steps.** R1 to R5_tests find every replacement once on part S as its closer left it (C-1 to C-3):
nothing to repair.

**What part S handed to R (decisions 149, 151; `K5_partS_HANDOVER.md` §5), answered in `stepR7.py`:**
- (a) `ut3_unscale_coordinates` reads the parts of `x` before anything is selected: rows **S4** (`x[1]`, the TT
  supercore, not one array: `TypeError`) and **S5** (`x[0]` of fewer than 3 axes; the TT supercore, the mode sizes
  or a mask not of the shape the Tucker supercore gives: `ValueError` naming the part, the shape found and the shape
  due), written into prose §0 as the closer's; the docstring's "What is checked" and "Raises". Test
  `TestTheUniformBackend::test_S4_S5_the_parts_of_x` (fails on the tree before R7: numpy's broadcast error).
- (b) `_core_shapes`' sequence branch (C-3) goes (decision 155, after 154 was withdrawn). **Corrected argument:** no
  uniform path reaches the branch. R1's own uniform reads close it: `_check_stacks` reads each store, `Vc` and each
  direction whole with `np.shape` in a uniform branch of its own before its `_core_shapes` calls, and `_read_K`
  returns from its uniform branch before its call; the one uniform call left is the sample's, refused before unless
  it is one array. **A store given as a sequence is not refused** (the reader checks the sample, the data, the
  directions, `Vc` and the held variables, not the stores; `frame_form` reads the layout off `frame[0]`): equal padded
  slices run, because numpy stacks them; ragged cores get numpy's `ValueError` ("inhomogeneous shape") in
  `_read_setting`, unchanged from part S and the tree before (part S's branch never answered a store: `_read_setting`
  reads `np.shape(U)` first). The trace (`k5/reach_trace.py`, run on both trees with `k5/reviewer_tools` on the path):

  | case | part S | part R | calls of the branch, S / R |
  |---|---|---|---|
  | frame `U`, padded slices, a tuple | runs | runs | 1 / 0 |
  | frame `L`, a list of slices | runs | runs | 1 / 0 |
  | the oracle's query, frame `U` a tuple | runs | runs | 1 / 0 |
  | frame `U`, ragged cores | `ValueError` (numpy's), in `_read_setting` | the same | 0 / 0 |
  | point `G`, ragged cores | `ValueError` (numpy's), in `_read_setting` | the same | 0 / 0 |

  Pinned by `TestTheUniformBackend::test_a_store_given_as_a_sequence_of_cores` (today's behaviour; the refusal of a
  store by its container is left to K7).
- (c) `_data_space_arrays`, `_check_y`, `_check_full_weight` are deleted by R1 (D5): checked, no reference left.
- (d) The reason for "select, then cast" (F-S1): no library text claimed the old reason (values); the engine's module
  docstring now states the true one (the numbers are the same cast first; the order keeps the junk out of the cast,
  where a float64 `1e200` overflows in float32 with numpy's warning). Prose §3, marked.
- (e) A `PackedVectors` as the sample (E1, E2) or a held `Jp` (E5): pinned on the engine by the builder's rows, and
  now through the twins (`test_E1_E5_a_PackedVectors_through_the_twins`).
- (f) A number as the sample or a held `Jp` (`test_a_number_as_the_sample_or_a_held_Jp`): **a 0-d array** is one
  array of the wrong shape, the engine's `ValueError` (E14's words for probe and apply, the index's row count for
  entries, `the held Jp has shape ()`); **a Python float** is not an array: the reader's `TypeError` (E1, E2, E5),
  as the table's rows say ("not one array"; `packing._form` reads a float as neither form). Decision 151 (a) speaks of
  "a 0-d array or a Python float" alike: on part S both met the `ValueError`; part R's reader comes first for the
  float. **For the orchestrator** (C-R3 below).

**What the builder left, done:** `stepR6.py` (prose §1's annotations of the data-space steps; C-R4); mutants M10 to
M15 (`k5/mutants_R.py`, record `k5/mutants_R_record.txt`); `released_rows.py` with rows B23, B24 (record
`k5/released_rows_records_R.txt`); the site scan (section A empty on the built tree: the deleted names appear only
as strings in the two tests that check they are gone and in a test's name, `test_check_pack_sample_unpack`); the
twins: 19 with the layer check (13 + 6); no library text counts them; prose §0's heading said 17, now 19.

**Slips fixed in the scripts:** `stepR3.py` moved the comment of `scales_dN = _selected(scales, ...)` three columns
left (kept now); `stepR2.py` wrote `ut3_full_sum`'s return as "a 0-d array unstacked", but it returns a numpy scalar
(`numpy.float64`, checked; the text before said "scalar"): "(a numpy scalar unstacked)", here and in prose §1.

**A red node the build's light runs missed, fixed in `stepR5_tests.py`:** `test_packed_frontend::TestEveryUniformMethod::
test_mode_sizes_and_width_compared`, row U6: R3 deletes the frontend's U6 (D9), and this test still matched its words;
the row now meets the backend's S3, as `test_data_preparation`'s U6 row does (the file was not in part T's list nor in
the build's runs).

**The light runs on `tree_final`** (logs in `scratchpad/k5_partR_close/logs/`): module doctests of the 13 touched
modules (79) and the three pages: pass. The 51 test files that name a changed module, each alone, `-n 2`
(`files_summary.txt`, then `files_final_a.txt` after the U6 fix): all pass. `test_dispatch.py`, the subset by `-k`
(unscale, packing, oracle, sampling, twins, probing, transposes, uniform derivatives, the program-size class, jit
uniform, pack_batch): 30 passed. The battery against part S's tree: 1,384 arrays and the oracle battery's 380, every
one bitwise. The gate at `d = 3, 5, 8`: 16 of 16 cases SAME on the compiled and on the traced count. The refusal
table: `TestTheUniformBackend`, 19 nodes, every row's exception type and words before the first `;`, each named fix
run. Mutants: 53 of 53 killed (`k5/mutants_R_record.txt`). Nothing left running.

**More than a slip (for the orchestrator):**
- **C-R1. The design's test item 5 was not built** (§5.1 item 5, part R's by §7.1: the 19 twins with `inf` and `nan`
  in every padding against their ragged twins; the oracle's `f`, `g`, `y_block_sumsq`, `f_resolution` with `inf` in
  a packed `y` and full weight against the ragged query). Neither the build notes nor the carry-over list it. Built
  in `stepR8_item5.py`: `test_sampling_typed::TestTheTwinsWithJunk` (one node, 18 subtests and `ut3_full_sum` on the
  clean point: it masks by a product, its cores' padding must be finite) and
  `test_oracle_data_space::TestTheOraclesOwnSums::test_inf_and_nan_in_the_padding_reach_no_query`.
- **C-R2. The design's mutant M13 is equivalent for values** (the oracle selecting after its metric: the selection
  discards the `inf` and `nan` the product makes, the numbers are the same, as F-S1 found for the cast). It survived
  the builder's and the existing tests; the new oracle test kills it by running under `warnings` as errors with a
  full weight of `0` beside a `y` of `inf` in the padding (`0 * inf` warns): the order is pinned as the cast's is.
- **C-R3.** Decision 151 (a) (see (f) above): a Python float sample is E1's `TypeError` after part R, a 0-d array the
  engine's `ValueError`. Recommendation: keep it (the table's rule, one reading of the form; the float's message
  names the packer, which is the right next step for a caller holding the wrong object). The test pins both.
- **C-R4.** Prose §1 lists `_with_K`'s `full_weight` among the steps' arguments that are only read; `_with_K` returns
  it placed in the form it was given, so R6 writes `typ.Optional[RaggedOrPacked]` in and out (the prose's own rule
  for a form passed and returned).

**The `typ.Any`s** (`scratchpad/.../logs/typ_any_S_vs_R.txt`, an `ast` scan of every signature, `sampling_definitions`
exempt): removed 27 (the steps' 18 by R6; the engine's and `computed_names`' `y` and `full_weight`, 4; the deleted
`_data_space_arrays`, `_check_y`, `_check_full_weight`, 3; the deleted `pack_sample`'s 2); added 7 (the refuser
`_require_uniform_engine_arguments`' `sample`, `y`, `full_weight`, `Vc`, `variations`, `core_directions`, and
`packing._packed_refusal_end`'s `value`: each takes any object in order to refuse a wrong one, as `_check_form`'s
`value`).
