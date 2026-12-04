# K5 part R: handover (written from the builders' records; the steps by the part R builder and its closer)

2026-12-04, 06:23 CT, on `k5-wip` (`HEAD` `fc2f6c57`, dev records only since part S; the library and tests there are
part S's commit `8f420e40`, approved in decision 153, checked: `git diff 8f420e40 HEAD --stat -- t3toolbox tests docs
examples` is empty; 153's minors carried to K7 are part S's, not listed here). Part R
is in the working tree, uncommitted: **29 files under `t3toolbox/` (12), `tests/` (14) and `docs/` (3), 1,480 lines
added, 522 removed; nothing under `examples/` or `README.md`, no new file** (`git diff --stat 8f420e40`). K5 whole
against K4's library `614676f9`: 45 files, 2,211 added, 732 removed. Built by the signed-off texts:
`K5_DESIGN_NOTE.md` revision 1 (§3.2, §3.4 to §3.10, §5.1 items 5, 7 to 10, §5.2's part R, §5.3 M10 to M15, §7.1's
part R), `k5/prose_edits.md` (§0 to §5, with the closer's marked additions); rulings `K_ARC_DECISIONS.md` 148, 151,
152, 154, 155, 156. The builders' records: `K5_partR_BUILD_NOTES.md` (§1 to §3 the builder, R-1 to R-10 and F-R1; §4
the closer, C-R1 to C-R4), `k5/partR_progress.md` (the builder's steps; "The closer"; "Job 2"; "For the handover's
writer"), `K5_partR_PREREAD.md` (the third reviewer's static first read), `k5/REVIEWER4_PLAN.md` (the fourth
reviewer's preparation, which R9 answers). Three builders in turn wrote these (the builder, then the closer in two
jobs); none wrote this file. **This handover is written by a fresh agent from those records;** §3 marks what it
verified itself and what it cites.

**The claim.** Part R makes the uniform backend take the packed form only: the engine on a uniform frame or point and
the 19 uniform twins refuse a ragged sample, index, data, weight, held variable, direction or `Vc` with a `TypeError`
that names the packer and the frame's padded width (the frontend's `PackedVectors` is told its `.array`);
`ut3_unscale_coordinates`, `pack_batch`, the oracle and the backend batch's reader do the same for theirs; a public
`sampling_variables.frame_padded_width` gives `N`; the conversions the backend made for its caller
(`ut3_operations.is_packed`, `pack_if_ragged`, the packers' re-export, `uniform_fitting.pack_sample`) are deleted.
**It changes no value:** every call that still runs gives part S's outputs bitwise (the batteries, §3). **It refuses
calls that ran on part S,** each a row of prose §0 (§5), and changes the words (and in two rows the exception type) of
calls that already raised. The evidence is §3.

**How part R is made, and how to make it again.** Every change is a script in `k5/steps/`, each taking a tree's root
and asserting each replacement exactly once; a script writes nothing unless every assertion passed and every new line
is within 120 columns. From part S's commit:

    cd dev/graded_messages/implementation/k5/steps
    BASE=8f420e40 TREE=<dir> ./remake.sh R1 R2 R3 R4 R5_tests R6 R7 R8_item5 R9

`remake.sh`'s header names this chain. On the working tree the steps were run in that order with the repository's
root (`python3 -B stepN.py ROOT`): R1 to R8_item5 before the suite, R9 after it, then decision 156's change of
`new_tests/partR_closer.py.txt` (R7's test text) applied. **Verified by this writer** (06:20 CT, after 156): the chain
on `scratchpad/k5_partR_handover/tree` gives `t3toolbox/`, `tests/`, `examples/` and `README.md` identical to the
working tree (`diff -r`), and `docs/` identical but for `docs/make.bat`'s line endings (equal with `\r` stripped; K4's
remake met the same) and the untracked local `docs/_build`, `docs/_static`.

By whom: R1 to R5_tests the builder; R6, R7, R8_item5, R9, the fixes in R2, R3 and R5_tests, and 156's test change the
closer. New test texts: `steps/new_tests/partR_uniform_backend.py.txt` (builder), `partR_closer.py.txt` (R7),
`partR_item5_twins.py.txt`, `partR_item5_oracle.py.txt` (R8), `partR_review_prep.py.txt` (R9).

## 1. What was built, step by step (against the note and the prose)

- **R1, the engine** (`backend/packing.py`, `backend/sampling_variables.py`; note §3.2, §3.5, D5; prose §0 E1 to E14,
  F1, §1, §3):
  - `packing._packed_refusal_end(value, fix)` (prose §0, in full): the end of every packed-only refusal, `; got a
    PackedVectors (its .array is the packed array)` for the frontend's class (by its type's name) and `; got <given>;
    <fix>` for anything else. `_check_against_z`'s last sentence: the engine calls it too.
  - `frame_padded_width(frame)` (new, public, in `__all__` after `frame_stack_shape`): `int(np.shape(frame[0])[-1])`
    of a uniform frame or point; F1's `TypeError` for a ragged one; `frame_form`'s error for anything else; a doctest.
  - `_require_uniform_engine_arguments` (new, private), called on a uniform frame after `frame_form` and before any
    shape is read: E1 (the input jets), E2 (the index), E3, E4 (a probe `y`, full weight), E5 (a held variable of the
    type of `z`; the fix says `c` for a held `Jp` or `r`), E8, E9 (each direction supercore), E10 (`Vc`), then E14 (a
    packed sample of fewer than `2 + m` axes). The oracle calls it too (O2).
  - The two `pack_if_ragged` sites go; `_uniform_index` reads an array only (its `np.asarray` of a sequence gone).
  - `_check_form`: E6 (a sequence where one array is due, any layout) and E7 (a `PackedVectors` there, two endings,
    R-3), both `TypeError`s that were `ValueError`s.
  - `_read_K` and `_check_stacks` read each supercore whole in a uniform branch of their own, in E11, E12, E13's words.
  - D5: `_data_space_arrays`, `_check_y`, `_check_full_weight` and `_check_block_weight` are deleted; `y` and the full
    weight are checked by the new five-line adapter `_check_data_space` over `packing._check_against_z` (R-4), the
    block weight by `jets._read_block_weight` (imported by name, R-8). `ut3_operations` is no longer imported.
  - The signatures of prose §1 (the engine's and `computed_names`' `y`, `full_weight`, `variations`,
    `core_directions`, `Vc` written as unions) and the engine's texts of prose §3 ("The uniform layout takes the
    packed form only", the docstring's sample, `y`, full weight and Raises paragraphs).
- **R2, the twins** (`backend/ut3_sampling.py`, 13 functions; `backend/utv_sampling.py`, 6; note §3.4, D14; prose §0
  T1, §1, §2): each checks its layer first (`_require_layout`, T1, naming the ragged twin); no mirror (a probe result
  is the packed array; `c` is held as given); the `Vectors` alias and the `ut3_operations` import go; the signatures
  and every docstring of prose §2, `ut3_probe_corewise_hessian`'s example packing its `ww` and `c`. The closer's fix
  in the step: `ut3_full_sum`'s return comment says "a numpy scalar unstacked" (it returns `numpy.float64`), here and
  in prose §1.
- **R3, the rest of the library and the deletions** (note §3.6 to §3.8, D7 to D9; prose §0 S1 to S3, B1, B2, O1, O2,
  W1; §1, §4):
  - `data_preparation.ut3_unscale_coordinates`: S1 (a ragged `x`), S2 (scales not one array), S3 (scales not `(d,
    N)`); its texts and doctest; imports `packing`, not `ut3_operations`. The closer's fix: the comment of `scales_dN =
    _selected(scales, ...)` kept in its column.
  - `uniform_fitting.pack_batch`: packs a ragged batch only (B1 for a member already packed or of another type, B2
    for a batch with no per-mode member, `<given>` by R-5); `N=None` is the largest mode size of its ragged members
    (a probe batch of `y` alone now packs); the entries index by `packing.pack_index`. `pack_sample` deleted.
  - `fitting`: O1 in `_y_metric_y_terms` (a probe `y` or full weight on a uniform frame not one array, naming
    `pack_batch`); O2 in `query` (the engine's reader on the sample alone, R-6); W1 in `LeastSquaresBatch._W` (a
    `PackedVectors` sample told its two ways back); texts; `ut3_operations` not imported.
  - `optimizers.py`: the translation's three `unpack_vectors` are `packing`'s.
  - The frontend (`uniform_tucker_tensor_train.py`, `uniform_manifold.py`): the six "any finite value" sentences and
    `PackedVectors`' (R-2) say "anything, `inf` and `nan` included"; row U6 (`scales.ndim != 2`) deleted (D9: the
    backend's S3 states it).
  - `ut3_operations`: `is_packed`, `pack_if_ragged`, the re-export of `pack_vectors` and `unpack_vectors` deleted;
    the module docstring rewritten.
- **R4, the pages** (prose §5; R-9: the pages use no roles, names written in backticks): `docs/uniform_equivalence_contract.md`
  ("The vector I/O boundary" retitled "one form per layer", its first paragraph, bullets, the end of "So the contract
  is not weakened", "The fill must be finite"); `docs/naming_conventions.md` (the fitting line); `docs/glossary.md`
  ("packed vectors" and its link to the renamed section).
- **R5_tests, the tests** (note §5.1 items 7, 9, 10; §5.2's part R; part T's left nodes): §2. The closer added the
  conversion of `test_packed_frontend`'s U6 row (red on the full chain, in no list).
- **R6, the steps' annotations** (the closer; prose §1's last paragraph on `sampling_steps`; C-R4): 18 `typ.Any`s of
  `sampling_steps` become `RaggedOrPacked` where the form passed is the form returned (`w_tilde_step`'s `r`,
  `r_step`'s `z`, `_with_K`'s `full_weight` in and out) and the written union where it is only read (`_modes`,
  `_weighted_sum`, `Jp_norm_sq_step`, `f_step`, `r_block_sumsq_step`, the weights of `w_tilde_step`, `r_step`'s `y`).
  No code changes. Three comments now name the packed probe form beside the ragged one.
- **R7, what part S handed to part R** (the closer; `K5_partS_HANDOVER.md` §5; decisions 149, 151, 155):
  `ut3_unscale_coordinates` reads the parts of `x` against the shapes its Tucker supercore gives before any selection
  (rows **S4**, a `TypeError`, and **S5**, a `ValueError` naming the part, the shape found and the shape due; added to
  prose §0 and marked as the closer's; its "What is checked" and "Raises"); `_core_shapes`' core-by-core read of a
  sequence on the uniform layout dropped (decision 155, §4); the engine's module docstring gives the true reason for
  "select, then cast" (decision 147; prose §3, marked); tests (§2).
- **R8_item5, the design's test item 5** (the closer; C-R1): the twins and the oracle with `inf` and `nan` in their
  padding (§2).
- **R9, three points of the fourth reviewer's preparation** (the closer; tests only, after the suite): a test that
  each twin refuses each of its per-mode arguments (a mutant in which `ut3_probe_corewise_hessian` packs a ragged `c`
  itself had survived every test, `REVIEWER4_PLAN.md`); `ut3_full_sum` given the junk like the other twins (it is
  one engine call; the test's docstring had said it masks by a product); `TestABackendUsersWalk` moved after
  `TestTheModule`'s last test (R5_tests had split that class). Also, in the records: prose §0's "Unchanged"
  paragraph corrected and marked (the words of `y`, the full weight and the block weight change on the ragged layout
  too).
- **Decision 156** (after R9): `test_a_store_given_as_a_sequence_of_cores` accepts `(ValueError, IndexError)` and
  says why (§4).
- **R10, four minors of the build review** (after the review; `K5_partR_REVIEW_r1.md` §9 items 1, 2, 4, 6; record
  `K5_partR_FIX_r1.md`): `numbers.Number` in part R's unions of `y`, the full weight and `r` where a number runs; the
  two `optimizers.py` comments back in their column; the store test pins "not yet the library's"; rows killing the
  reviewer's mutants C8, D7, F2. Annotations, spaces and tests only.

## 2. The tests

**The tally against part S's suite** (`k5/partR_records/tally_S_vs_R.txt`, read here line by line; the suite ran on
R1 to R8_item5): 2,014 nodes to 2,041, **40 differ**:

| nodes | what | why |
|---|---|---|
| 20 new | `test_ragged_sequences::TestTheUniformBackend` (item 10): `test_T1_each_twin_refuses_a_ragged_point_or_frame` (19 subtests), `test_E1_E2_each_twin_refuses_a_ragged_sample` (18), `test_E1_the_input_jets` (4), `test_E2_the_entries_index` (4), `test_E3_E4_the_data_and_the_full_weight` (4), `test_E5_a_held_variable_of_the_type_of_z` (6), `test_E6_E7_a_held_variable_due_as_one_array` (2), `test_E8_E9_E10_the_directions_and_Vc` (8), `test_E11_E12_E13_the_supercores_whole` (5), `test_E14_a_packed_sample_of_too_few_axes`, `test_S1_S2_S3_ut3_unscale_coordinates`, `test_B1_B2_pack_batch` (5), `test_O1_O2_W1_the_oracle_and_the_batch` (2), `test_F1_frame_padded_width` (2; item 7, R-10), `test_the_deleted_names_are_gone` (5), `test_the_twins_give_the_ragged_values_on_packed_input` (the builder's 16); `test_S4_S5_the_parts_of_x` (5), `test_E1_E5_a_PackedVectors_through_the_twins` (decision 149), `test_a_number_as_the_sample_or_a_held_Jp` (2; C-R3), `test_a_store_given_as_a_sequence_of_cores` (decision 155) (the closer's 4, R7) | the refusal table, every row, the words before the first `;` exactly, the named fix asserted and run (§9 says which fixes are checked against the ragged layer) |
| 3 new | `backend/test_uniform_fitting::TestPackBatchPacksARaggedBatchOnce`: `test_each_member_packed_alone_is_refused` (3), `test_a_batch_with_no_per_mode_member` (3), `test_the_width_and_the_packed_members` | item 9 (the members against a hand-written pad) |
| 1 new | `test_import_graph::TestImportGraph::test_the_uniform_sampling_backend_does_not_import_ut3_operations` (4) | §5.2 |
| 2 new | `test_oracle_data_space::TestTheOraclesOwnSums::test_inf_and_nan_in_the_padding_reach_no_query` (2); `test_sampling_typed::TestTheTwinsWithJunk::test_each_twin_against_its_ragged_twin` (18) | item 5 (R8): against the ragged query and the ragged twins, the oracle's under warnings as errors |
| 1 new | `test_packing::TestABackendUsersWalk::test_check_pack_sample_unpack` | item 7's walk |
| 1 new, 1 gone | `test_packing::TestTheModule::test_the_packers_are_not_re_exported` (4) in place of `test_the_re_exports_are_the_same_functions` | §5.2: the subject deleted |
| 1 new, 1 gone | `test_sampling_uniform::TestPackedJets::test_a_ragged_sample_is_refused_naming_the_packer` in place of `test_a_ragged_sample_is_packed_by_the_engine` | §5.2: renamed, E1 with its fix run |
| 2 new, 2 gone | `test_packing`'s `test_it_imports_only_common_and_the_jet_shape_reader` and `test_no_backend_module_but_packing_names_its_checkers` (47) ran as `TestABackendUsersWalk::...` in place of `TestTheModule::...` | **a slip of R5_tests** (the walk's class put inside `TestTheModule`), found by reading the tally, moved back by R9: R9's rerun of the file shows both under `TestTheModule` (checked in `partR_records/R9_test_packing.log.gz`) |
| 3 fewer subtests | `test_engine_data_space::TestTheUniformEdgeOfOne`: `test_finite_junk_in_the_padding_of_y_and_the_full_weight` 6 -> 4, `test_mixed_edges` 8 -> 4, `test_modes_with_different_size_1_axes` 4 -> 2 | the uniform rows that handed the engine a ragged `y` or full weight: a list is now E3/E4 (in `TestTheUniformBackend`); mixed edges and modes with different size-1 axes stay ragged only (one packed array cannot hold them) |
| 2 fewer subtests | `test_sampling_functions::TestTheUniformTwins`: `test_the_point_twins`, `test_the_tangent_twins`, 13 -> 7 each | R-10: their ragged-sample rows are `TestTheUniformBackend`'s E1/E2 rows; the packed rows stay |

Nodes: 2,014 + 31 new - 4 gone = 2,041; subtests 95,078 + 172 new - 47 gone - 20 fewer = 95,183 (computed from the
tally here). Every other node of part S is present with its outcome and subtest count.

**Converted with their outcome and count unchanged** (so the tally does not list them; from part T's left list,
`k5/partT_LEFT_FOR_PARTS_S_AND_R.txt`, and R5_tests' header): `test_sampling_uniform::TestPackedJets::test_pack_vectors_with_jet_axes`
(its `pack_if_ragged` line gone); `TestTheUniformStackCheck::test_a_size_1_C_on_one_supercore` (E11's words);
`test_engine_data_space::...::test_y_and_the_weight_constant_over_the_edge`; `test_sampling_functions::TestTheCoreSizesOfTheDirections::test_a_core_axis_of_size_one_raises`
(E12); `test_oracle_data_space::TestPacking::test_pack_batch_packs_the_weight_by_the_rule_of_y` and
`test_ragged_sequences::TestTheBatchReadsAnIndexInItsForm::test_ragged_and_packed` (a packed batch packed again: B1);
`TestTheOraclesOwnSums::test_the_engine_s_rule_when_the_engine_is_not_asked` (O1); `backend/test_uniform_fitting::TestPackSampleAndData::test_the_forms`
(its `pack_sample` rows gone); `test_frontend_sampling::TestTheChecks::test_a_malformed_sample_raises` (E14);
`test_import_graph::...::test_the_jet_and_preparation_modules_import_downward` (`data_preparation`'s set);
`test_sampling_graph::TestChecks::test_a_held_variable_of_a_wrong_form_raises` and
`test_sampling_apply::TestTheStartNode::test_a_held_z_has_the_apply_shape` (E6: `TypeError`, the layer's rule,
decision 97, not a weakening); `test_ragged_sequences::TestTheRefusals::test_the_table` (D5's words);
`test_packed_frontend::TestEveryUniformMethod::test_mode_sizes_and_width_compared`'s U6 row (S3's words; the closer).
The third reviewer found the 21 left nodes all converted or replaced as designed (`K5_partR_PREREAD.md`, "The tests").

**After the suite** (tests only, so no second full suite; the three files rerun alone, `-v -n 2`, logs in
`k5/partR_records/`; counts read from the logs here):
- R9: `test_ragged_sequences` 41 passed, 1,023 subtests (the suite: 40 nodes, 1,005: `+test_each_twin_refuses_each_of_its_per_mode_arguments`,
  18 rows: E5 through the probe transpose and Hessian, E6, E8, E9 through every twin that takes them);
  `test_sampling_typed` 15 passed, 578 subtests (the suite: 577; `TestTheTwinsWithJunk` 18 -> 19, `ut3_full_sum`);
  `test_packing` 41 passed, 537 subtests (the suite's counts; the two tests back under `TestTheModule`).
- Decision 156: `test_ragged_sequences` rerun alone, 41 passed, 1,023 subtests (the closer, `partR_progress.md`,
  "Decision 156"; **and this writer, on the remade copy, `-n 2`: 41 passed, 1,023 subtests**).

## 3. The evidence

Environment: Python 3.11.15, numpy 2.x, jax 0.10 (`t3toolbox`); the floor `tttt`: Python 3.9.19, numpy 1.22.4, jax
0.4.30. **W** = run or read by this writer (06:00 to 06:25 CT); every other row is cited from the record named.

| check | command | result | source |
|---|---|---|---|
| the base | `git diff 8f420e40 HEAD --stat -- t3toolbox tests docs examples` | empty | **W** |
| the reproduction | `BASE=8f420e40 TREE=<dir> ./remake.sh R1 ... R9`, `diff -r` | identical (`make.bat`'s line endings and untracked Sphinx folders aside) | **W**; the closer, after R9 and after 156 (`partR_progress.md`) |
| **the suite** (R1 to R8_item5) | `pytest tests/ -v -n 2 -p no:cacheprovider`, `python -B`, detached | **2,033 passed, 7 skipped, 1 xfailed, 95,183 subtests, 0 failed** (2,130.75 s); one warning, part S's (adam on a manifold, `oracle_sweeps/sweep_optimizers.py`) | `k5/partR_suite_v.log.gz`, its last line read (**W**: no `FAILED`, `ERROR` or `SUBFAIL` in it) |
| the tally against part S | `python3 k1/tally.py <part S log> <part R log>` | 40 nodes differ, every one in §2 | `k5/partR_records/tally_S_vs_R.txt` (**W**: read and summed) |
| R9's three files, 156's file | each alone, `-v -n 2` | §2 | `k5/partR_records/R9_test_*.log.gz` (**W**: read); 156: `partR_progress.md`, and **W** |
| the gate's other steps (with R9) | `run_gate.sh --detach -n 2 -l <dir> doctest-modules doctest-quickstart doctest-pages examples sphinx` | modules 342 passed; quickstart 1 file, 0 failed; pages 47 files, 0 failed; examples 14, 0 failed; **Sphinx `-W` 0 warning or error lines** (788 s); the lowest MemAvailable over the steps 11,063 MB | `k5/partR_records/gate_results.tsv` (**W**: read) |
| the examples' printed lines | the gate's logs against part S's gate's (`scratchpad/k5_partS_close/job2/gate/examples/`) | identical but timing lines (one per example in six, six in `fit_probe_display`, none in the other seven). Part S's handover compared its seven uniform examples with part T's tree in the same way; so "identical to the tree before K5" (note §7.1) holds by that chain | `partR_progress.md`, "The gate without its suite" |
| the built pages | read after the gate | the vector I/O section ("one form per layer", the backend user's pack with `frame_padded_width`), "What the padding may hold", the glossary's "packed vectors" (its link resolves to `the-vector-i-o-boundary-one-form-per-layer`), the naming page's fitting line; `frame_padded_width` has its API page; no built page names a deleted name, no `:py:` role names one in the sources | `partR_progress.md` |
| **the slow tier** (with R9), serially, each file alone | `T3TOOLBOX_SLOW_TESTS=1 pytest FILE -v` | `test_oracle_sweep` 7 passed, 12,790 subtests; `backend/test_uniform_curvature` 45 passed, 286; `test_sampling_uniform` 29 passed, 15,719: part S's slow-tier counts | `partR_progress.md` (logs in `scratchpad/k5_partR_close/job2/slow/`, not kept in `k5/`); part S's in `k5/partS_evidence_record.txt` |
| **the floor** (`tttt`, with R9), serially, each changed test file alone | `pytest FILE -q` (no subtests plugin) | 13 of 14 green on the first pass: `test_sampling_typed` 15, `test_packing` 41, `test_engine_data_space` 16, `test_sampling_functions` 22, `test_oracle_data_space` 16, `backend/test_uniform_fitting` 22, `test_frontend_sampling` 12, `test_sampling_graph` 26, `test_sampling_apply` 13, `test_import_graph` 10, `test_data_preparation` 30, `test_sampling_uniform` 27 + 2 skipped (slow), `test_packed_frontend` 44 + 1 skipped (the file's own jax-version row); `test_ragged_sequences` 40 passed, 1 failed (the store test, decision 156); after 156: 41 passed, **14 of 14** | `partR_progress.md` (logs in `scratchpad/k5_partR_close/job2/floor/`, not kept in `k5/`); **W**: the store node alone on `tttt`, 1 passed |
| the program-size gate | `k5/gate_program_size.py --d 3 5 8`, and `--jaxpr` | 16 of 16 cases the same in `d`, compiled and traced, on jax 0.10 and on the floor's jax 0.4.30; in the suite `TestTheProgramIsTheSameInD` green | build notes §4, `partR_progress.md` |
| **the values against part S** | `k5/battery.py`, `k5/battery_oracle.py` on part S's tree and on part R's (`tree_final`, before R9: tests only after it) | **1,384 arrays and the oracle battery's 380: every one bitwise** | build notes §4; decision 152. Independently, the third reviewer: `k5_values.py` 550 of 550 arrays bitwise, and of 195 malformed calls the 45 that run on both trees bitwise (`K5_partR_PREREAD.md`) |
| the junk matrix | the third reviewer's `k5_junk_matrix.py` on part R | every block clean (engine 444, held 444, twins 822, oracle 84, unscale 27); the cast only its four designed `'w'` rows | `K5_partR_PREREAD.md` |
| the refusal table | `TestTheUniformBackend` (in the suite) | every row of prose §0, words before the first `;` exact, each named fix asserted and run (§9: which against the ragged layer) | the suite; the fourth reviewer's `r4_table.py` on R1 to R8_item5: 150 of 150 rows, whole message, fix run, engine and twin rows again under `jax.jit` (part S: 19 of 150) (`REVIEWER4_PLAN.md`, a preparation, not a verdict) |
| the released rows | `PYTHONPATH=<tree> python -B k5/released_rows.py` on 2026.5.0, part S, part R | part R: B1, B3, B6, B7, B9 to B12, B14 to B16, B23 the table's `TypeError` naming the packer; B16b T1 (part S: the engine's ragged-sample words, the wrong subject); B18 to B22 `AttributeError`; B2, B4, B5, B8, B13, B17, B24 run, part S's shapes; B23 and B24 below (§5) | `k5/released_rows_records_R.txt` (**W**: read; and its `== tree` rows diffed against the prototype's `== proto` record, `k5/released_rows_records.txt`: **every row the same outcome and exception type**; the words differ where prose §0's revision 1 changed them after the prototype ran, e.g. "one packed array, (d,)+..." and "pack them once") |
| the mutants | `python3 -B k5/mutants_R.py <tree> <python> [NAME]` (KILLED only by a failed node or subtest) | **53 of 53 killed** on R1 to R8_item5: M10 per row (E1 to E14, the end helper, S1 to S5 and S5b, B1, B2, O1, O2, W1, F1: 27), M11 per twin (19), M12, M13, M13b, M5i, M5o, M14, M15. **M16** (the probe Hessian packing a ragged `c` itself, the fourth reviewer's survivor): **killed by R9's test** | `k5/mutants_R_record.txt` (53 lines; M16 is not in it); **W**: M16 alone on the remade copy (R1 to R9): `KILLED (1 failed, 1 passed, 17 subtests passed)`, the copy restored (`diff -r` with the working tree's `t3toolbox/`: empty) |
| the public surface | `k5/surface_and_imports.py <8f420e40 tree> <working tree>` (`__all__` by `ast`) | added `sampling_variables.frame_padded_width`; removed `uniform_fitting.pack_sample`, `ut3_operations.is_packed`, `pack_if_ragged`, `pack_vectors`, `unpack_vectors`; nothing else (note §7.1's list exactly) | `k5/partR_records/surface_and_imports.txt` (**W**: read) |
| the import graph | the same tool | 382 -> 376 edges: added `data_preparation -> packing`, `optimizers -> packing`; removed `-> ut3_operations` from `data_preparation`, `fitting`, `sampling_variables`, `uniform_fitting`, `ut3_sampling`, `utv_sampling`, `optimizers`, and `ut3_operations -> packing` (the re-export) | the same record (**W**: read) |
| the signatures | `sigscan.py` (part S's closer's) | changed: the added `_packed_refusal_end`, `_check_data_space`, `_require_uniform_engine_arguments`, `frame_padded_width`; the removed `_check_block_weight`, `_check_full_weight`, `_check_y`, `_data_space_arrays`, `pack_sample`, `is_packed`, `pack_if_ragged`; every call of them in the library and tests matches | `k5/partR_records/sigscan.txt` |
| the kept text | `python3 k1/kept_text_check.py 8f420e40` | every changed statement is part R's (the list) | `k5/partR_records/kept_text.txt` |
| the text scan | `python3 k5/text_scan.py` on the built tree | 32 lines: the builder's record but for the two lines of the engine's "Junk" paragraph re-flowed by R7's sentence; the kept (true) lines and the narrative left to P19 / K7 (prose §6) | `k5/partR_records/text_scan.txt` |
| the deleted names | `k5/k5_sites.py` section A; grep of docs, examples | none but the strings of the two absence tests and a test's name (`test_check_pack_sample_unpack`) | build notes §4 |
| the store paths | `PYTHONPATH=<tree>:k5/reviewer_tools python -B k5/reach_trace.py` | no case reaches `_core_shapes` with a sequence on the uniform layout (0 calls each); padded slices as a tuple or a list run (the engine and the oracle); ragged cores of a frame's `U` or a point's `G` raise in `_read_setting`: `ValueError` on numpy 2, **`IndexError` on numpy 1.22** | build notes §4 (b); **W**: run on the remade copy on both environments |
| the `typ.Any`s | `python3 k1/any_table.py . --base 8f420e40` | 9 left in the signatures part R touched (§6); 27 removed, 7 added | `k5/partR_records/any_table.txt` (its header's "K1" is the tool's label); the 27 / 7 from build notes §4 |
| light runs on the final copy | each test file naming a changed module alone, `-n 2` | 51 files green (before 155); after 155 the 27 files naming `sampling_variables` (but `test_dispatch`) green; `test_dispatch` by `-k` subsets, 30 passed; the full `test_dispatch` (111 passed, 908 subtests) ran on R1 to R5_tests only, and in the suite | build notes §4; `partR_progress.md` |

Not run on part R: CI (the orchestrator's, after the commit); the dual-engine witness and the values node by node on
the suite's calls (the note asks them of parts T and S; the fourth reviewer plans `r3_dual.py` on part R).

## 4. Readings, departures and decisions

**The builder's** (`K5_partR_BUILD_NOTES.md` §1; accepted in decision 148):
- **R-1:** the twins are **19** (`ut3_sampling` 13 with `ut3_full_sum`, `utv_sampling` 6), not the 17 of the note and
  the prose; all get T1. Prose §0's heading now says 19.
- **R-2:** six texts K5 makes false that the prose did not cover, rewritten: `_check_against_z`'s last sentence,
  `PackedVectors`' docstring (the FINITE line), the split sentence of `probe_corewise_transpose`, `_check_form`'s and
  `_uniform_index`'s refusal sentences, `_check_stacks`' sentence naming the deleted checkers.
- **R-3:** E7's two endings told apart by the expected value (a mode axis or not).
- **R-4:** the engine's own adapter `_check_data_space` over `packing._check_against_z` (`fitting`'s cannot be shared:
  `fitting` imports the engine).
- **R-5:** `pack_batch`'s `<given>`: "one array (packed already)" for an array, else `packing._given`'s words.
- **R-6:** O2 is the engine's reader called by the oracle with the sample alone.
- **R-7:** decision 147's word: no library text claimed the old reason; the prose §3 sentence kept (true).
- **R-8:** the engine does not import `jets` as a module (a local named `jets` in `_shape`); `_read_block_weight` by
  name, as `_lowest_precision_dtype`.
- **R-9:** the pages use no roles: the prose's `:py:` names written in backticks; the glossary's link follows the new
  section title.
- **R-10:** the twins' test keeps its packed rows; its ragged rows are `TestTheUniformBackend`'s; item 7's
  `frame_padded_width` test is there (F1), not in `test_sampling_variables`, with the walk in `test_packing`.
- **F-R1 (part S's, not R's):** a positional call of `_read_setting` in `test_sampling_variables` red on parts T and S;
  fixed in part S (decisions 148, 149).

**The closer's** (build notes §4; ruled in decision 152):
- **C-R1:** item 5 had not been built: built (R8_item5).
- **C-R2:** the design's mutant M13 (the oracle selecting after its metric) gives the same values; it is killed by the
  oracle test running with warnings as errors, a `0` full weight beside an `inf` in `y`'s padding (`0 * inf` warns):
  the order is pinned as part S's cast is (decision 147).
- **C-R3:** part R narrows decision 151 (a) to the 0-d array. A Python float as the sample or a held `Jp` is not an
  array: the reader's `TypeError` (E1, E2, E5); a 0-d array is one array of the wrong shape: the engine's
  `ValueError`. Ruled: the table's behaviour stands. Pinned by `test_a_number_as_the_sample_or_a_held_Jp`.
- **C-R4:** `_with_K` returns its full weight in the form given: `typ.Optional[RaggedOrPacked]` in and out, not the
  prose's written union; the prose's line marked.
- **Rows S4, S5** (decision 151 (b)): added to prose §0, marked as the closer's, **for the reviewer to judge as
  texts**. `r` is read off the TT supercore's last axis and `(r, n, r)` expected: a uniform tensor has one `r` (the
  third reviewer checked this assumption, `K5_partR_PREREAD.md` §2).
- Slips fixed in the steps: `stepR3.py`'s comment column; `stepR2.py`'s "0-d array" for a numpy scalar; the U6 row
  (`stepR5_tests.py`); R5_tests' split class (R9).

**The dropped branch and the stores (decisions 154, 155, 156).** R7 drops `_core_shapes`' core-by-core read of a
sequence on the uniform layout (part S's C-3). The third reviewer's first read found that the engine's reader does not
check a uniform frame's stores, so a store given as a tuple or a list still reaches the engine; decision 154 ruled to
keep the branch. The closer traced it (`k5/reach_trace.py`, build notes §4 (b)): on part R no store reaches the branch
(R1 reads each store whole in `_check_stacks`' and `_read_K`'s uniform branches), and part S's branch never answered a
ragged store in the engine's words (`_read_setting` reads the store's shape first). **Decision 155: the branch stays
dropped, its docstring ("only one array reaches here") stands, a test pins today's behaviour; the refusal of a store
by its container is K7's.** A store given as a sequence is not refused: padded slices run, bitwise the supercore's
result (numpy stacks them); ragged cores error in `_read_setting`. **Decision 156:** on numpy 1.22 a list of ragged
cores becomes an object array and the reader raises `IndexError`; numpy 1.24 and later raise `ValueError` (CI's floor
leg resolves to 1.26). The test accepts either and says it pins that the call errors and is not yet refused by the
library. Verified here on both environments (§3, the store paths).

**Noted, not slips:** the rules stated once (`y`, the full weight) raise without the `sampling_variables:` prefix on
both layouts, by prose §0's own words ("The rules stated once"; decision 154; `K5_partR_PREREAD.md` finding 3).

## 5. What changes for a caller (part S against part R)

**Refused now, ran on part S** (each a row of prose §0): a ragged or list sample on a uniform frame (E1); an index as
a tuple, a list, a nested list or `(True, 0, 1)` (E2; on part S read as one array, bools as 0 and 1); a ragged probe
`y` or full weight (E3, E4; part S packed it); a ragged held `Jp` or `r`, the `c` of a probe transpose or Hessian
(E5); padded tuples or lists as `V`, `H`, `D_dot`, `L_dot`, `Vc` (E8 to E10); a Python float as the sample or a held
`Jp` (E1, E2, E5; part S's `ValueError` on its shape); ragged scales (S2), 0-d scales (S3), a TT supercore
given as a tuple (S4; part S returned it as an array); a batch already packed, or mixed, to `pack_batch` (B1; part S
returned it as it was); a ragged probe `y`, full weight or sample to the oracle's sums on a uniform frame (O1, O2;
part S packed them). The third reviewer counted 17 of 195 malformed calls that ran on part S and are refused, each a
designed row (`K5_partR_PREREAD.md`).

**Raised before and raise now in the table's words:** E6 and E7 change the exception from `ValueError` to `TypeError`
(a held variable given a sequence or a `PackedVectors` where one array is due); E11 to E14 name the supercore whole
(`U has shape`, not `U[0]`); S5 (a part of `x` of the wrong shape: numpy's broadcast `ValueError` on part S); the
rules stated once (D5) on **both layouts** (prose §0, "Unchanged", corrected: the old and the new words listed there);
W1 names `.unpack()` and `.array`; T1 for a ragged point given to a twin (B16b); a batch with no per-mode member
(B2's `ValueError`; part S met an `IndexError`); the frontend's `unscale_coordinates` with scales not `(d, N)`: S3's
words for U6's. The third reviewer counted 72 of the 195 calls that raise on both trees and now carry the table's
words.

**Runs now, raised on part S:** `pack_batch` of a probe batch of `y` alone (no sample) with `N=None`, packed to `y`'s
width (note §3.7).

**Unchanged:** every call of the right form runs with part S's values bitwise (§3). The frontend's refusals (K4's)
but U6 and the ragged layer's but the rules stated once. **A packed array carries no mode sizes** (B24): a mode packed
by its caller for other sizes at the same `N` is read against the frame's sizes with no error: the stated
precondition (the engine's, the twins' module texts). Its ragged form, dropped silently by 2026.5.0 (B23: a mode wider
than its `N_i`, its extra entry cut), is now refused (E1).

## 6. The `typ.Any`s (for the maintainer's audit)

`k1/any_table.py . --base 8f420e40` (`k5/partR_records/any_table.txt`): **9 left in the signatures part R touched:**

| signature | parameter | why `typ.Any` |
|---|---|---|
| `backend/packing.py::_packed_refusal_end` (new) | `value` | any object a caller gave where one array is due, read for its type only (as K4's `_ragged_refusal_end`) |
| `backend/sampling_variables.py::_require_uniform_engine_arguments` (new) | `sample`, `y`, `full_weight`, `Vc`, `variations`, `core_directions` | a refuser takes any object in order to refuse a wrong one |
| `backend/sampling_variables.py::computed_names` (changed) | `sample` | accepted and not read (`None` allowed) |
| `backend/sampling_variables.py::sampling_variables` (changed) | return, `typ.Tuple[typ.Any, ...]` | heterogeneous by `want` |

Removed by part R: 27 (R6's 18 in `sampling_steps`; the engine's and `computed_names`' `y` and `full_weight`, 4; the
deleted `_data_space_arrays`, `_check_y`, `_check_full_weight`, 3; the deleted `pack_sample`'s 2); added 7 (the
refuser's 6 and `_packed_refusal_end`'s `value`) (build notes §4). Left in signatures part R did not touch (the
audit's, prose §1): `_closure_facts`' and `_read_setting`'s `held_Jp`, `_check_form`'s `value`, `_mask_variable`'s
`value`. (The audit is now planned at the start of the matcher arc, `K_BRIEF.md` §5.)

## 7. What part R leaves to later slices, by name

- **K7 (the guards):** refusing a uniform frame's store (or a point's core) given as a sequence, by its container (a
  `TypeError` naming the store); today padded slices run and ragged cores raise numpy's exception, **whose type
  varies by numpy generation** (`ValueError` from 1.24, `IndexError` on 1.22), pinned by
  `test_a_store_given_as_a_sequence_of_cores` (decisions 154 to 156). The hostile default of the tests' helpers and
  the coverage meta-test (note §5.1, "left for K7"); `TestKpAtTTSlack`'s negative controls keep finite junk (F8).
- **K7 or P19:** E7's second ending ("an apply or entries c has no mode axis: its .array is not one either") is also
  what a probe kind's held `f`, `r_block_sumsq` or `Jp_norm_sq` given a `PackedVectors` is told: the signed-off
  table's words, to look at (decision 156; `REVIEWER4_PLAN.md` question 2).
- **K6** (note §3.9): `jets.prepare_*_derivative_data`'s and the probe metric's refusals of a `PackedVectors` (K4's
  C5, raw-backend half); `check_coordinate_scales`' exception type (K4's O7). The text scan's kept EITHER lines in
  `jets.py` are these helpers'.
- **P17:** the old call form's entries index given a `PackedVectors` (`tuple(index)` in `_old_fit`; K4's C5); the
  uniform examples' packing line (they use the 2026.5.0 call form, which the translation packs; note §6).
- **The `typ.Any` audit:** §6.

What K4 left to K5 and part R answers: O6 (`frame_padded_width`); the backend's uniform functions taking both forms
and mirroring (`ut3_sampling`, `utv_sampling`, the engine); the engine's half of C5 (a held apply or entries `c` given
a `PackedVectors`: E7, where part S said "the held Jp has shape ()") and `_W`'s (W1); `pack_batch`'s raw `IndexError`
(B2); `uniform_equivalence_contract.md`'s "packedness mirror" title and the glossary's entry (R4).

## 8. For P19 (released behaviour of 2026.5.0 that changes; the pages still to change)

Released behaviour (`k5/released_rows_records_R.txt`, `== rel` against `== tree`):
- Ragged input to the uniform backend is refused, naming the packer and `N`: `ut3_probe`, `ut3_apply`,
  `ut3_entries` (an index as a tuple), the transposes, `utv_probe`, `utv_apply`, `utv_probe_transpose`, the probe
  Hessian (B1, B3, B6, B7, B9 to B12, B14 to B16). The packed forms run with the released numbers (B2, B4, B5, B8,
  B13, B17).
- **A released silent wrong answer closed (B23):** a ragged mode wider than its `N_i`, within `N`, was packed and its
  extra entries dropped with no error; it is now refused. What stays a stated precondition (B24): the same mode packed
  by the caller is read against the frame's sizes with no error.
- **Names gone** (`AttributeError`): `ut3_operations.pack_vectors`, `unpack_vectors` (their home is `packing`, since
  K2), `ut3_operations.is_packed`, `pack_if_ragged` (no replacement: the backend never converts a form),
  `uniform_fitting.pack_sample` (use `uniform_fitting.pack_batch`, or `packing.pack_vectors` / `pack_index`) (B18 to
  B22).
- A 2026.5.0 transpose call with `c` first now gets `frame_form`'s `ValueError` (the twin's layer check reads `c` as
  the point), where part S gave `pack_vectors`' `TypeError` (`REVIEWER4_PLAN.md`, its row R25). The released argument
  orders changed in the P slices, not in K5 (note §3.10).
- The words of `y`, the full weight and the block weight change on the ragged layout too (prose §0, "Unchanged",
  corrected: the old and new words listed there); the exceptions do not change.
- `UniformTuckerTensorTrain.unscale_coordinates` with scales not `(d, N)`: the backend's S3 words, not U6's.

Pages and the release process: the project guide's slow-tier command must gain `tests/test_sampling_uniform.py`
(decision 151; `run_gate.sh` already runs it); the narrative pages of prose §6 that still describe the product masking
or finite junk (`docs/contributor/testing_strategy.md` "finite garbage", `docs/uniform_masks_vs_ranks.md`,
`docs/contributor/weighted_internals.md`, `verification_records.md`, `fitting_internals.md`, the glossary's FINITE
lines; the text scan lists them); the upgrade note for all of the above.

## 9. What no reviewer has read yet, and what the closer checked of each

The third reviewer's first read (`K5_partR_PREREAD.md`, "Not done") left these; R9 and decision 156 came after it.
The closer's account is `partR_progress.md`, "Read by nobody but the closer":
- **R6's annotations, function by function against what passes.** The closer: `_modes`, `_weighted_sum`,
  `Jp_norm_sq_step`, `f_step`, `r_block_sumsq_step` only read their object (a tuple or a list for a ragged probe
  object, one array for a packed one or for apply and entries): the written union; `w_tilde_step`, `r_step`: form in,
  form out, `RaggedOrPacked`; `_with_K` returns the full weight placed in its form: `typ.Optional[RaggedOrPacked]`;
  the steps' tests and doctests green, the gate flat.
- **The alignment of the signature comment columns** (R6, and R1's engine and `computed_names`). The closer: each
  parameter's `#` in the column of its neighbours; a type too long for the column on its own line with its comment
  below in that column, as the engine's signature; checked by reading R6's diff and by the step's 120-column
  assertion. Not checked by any tool.
- **The three pages.** The closer: rendered and read after the gate (§3).
- **Each named fix in the refusal class.** The closer read the class test by test: **run and checked against the
  ragged layer** for E1 (and a `PackedVectors`' `.array`), E2, E3/E4, E5 (the transpose's TT blocks), E8/E9 (`Jp`
  against `tv_probe`, `t3_probe_corewise_tangent`), S1 to S3 (dense), O1 (`y_block_sumsq`), F1 (the widths); **run,
  no value asserted:** T1 (the uniform object), E6/E7 (an apply `c` as one array), S4/S5 (the good parts), B1/B2 (the
  packed `y`'s shape); **no fix to run** (the refusal only): E10, E11 to E14, O2 (the engine's E1/E2 through the
  oracle), W1, R9's per-argument rows (their packed forms run for the probe Hessian and `utv_probe` only). The fourth
  reviewer's `r4_table.py` runs every fix against the ragged layer, outside the suite (§3).
- **The closer's texts, marked in the prose for the reviewer:** rows S4 and S5 (prose §0); the corrected "select,
  then cast" sentence (prose §3); `_with_K`'s annotation (prose §1); the corrected "Unchanged" paragraph (prose §0).
- **R9's test and decision 156's form of the store test** (after every read): the closer ran them; this writer reran
  `test_ragged_sequences` (numpy 2) and the store node (numpy 1.22), and M16 against R9's test (§3).

## 10. Gaps and inconsistencies in the records (for the reviewer)

- `partR_progress.md`, "Job 2", says the tally's new `TestTheUniformBackend` nodes are **24**; the tally and the suite
  log have **20** (16 of the builder's, 4 of the closer's; 21 after R9). The 40 differing nodes add up with 20 (§2).
- `partR_progress.md`, "For P19", says "the three names gone" and lists five.
- `K5_partR_BUILD_NOTES.md` §4 C-R1 says `ut3_full_sum` "masks by a product, its cores' padding must be finite", and
  `K5_partR_PREREAD.md` §5 agrees; both are corrected by R9 (it is one engine call; `inf` and `nan` in its point's
  padding give the clean sum), not in place.
- `k5/mutants_R_record.txt` stops at 53 rows on R1 to R8_item5; M16's kill on R9 was recorded only in prose
  (`partR_progress.md`) until this writer ran it (§3).
- `stepR7.py`'s header lists its tests but not `test_a_store_given_as_a_sequence_of_cores` (added to R7's test text
  after decision 155, changed by 156); the remake gives it.
- The slow tier's and the floor's logs are in `scratchpad/k5_partR_close/job2/` only, not kept under `k5/`; their
  counts are in `partR_progress.md`.
- The suite ran before R9 and 156; the three files R9 changed and the one 156 changed were rerun alone (§2); the gate
  ran on the tree with R9, before 156 (a test-only change, outside the gate's doc steps).

## 11. For the orchestrator

- **Decided within the texts** (recorded in the build notes and the prose, ruled in 148, 152): R-1 to R-10, C-R1 to
  C-R4, rows S4 and S5, the slips fixed in the steps.
- **Ruled:** the dropped branch and the store test (154, 155, 156); C-R3's narrowing of 151 (a) (152).
- **Left, by name:** §7 (K6, K7, P17, the audit) and §8 (P19).
- This writer ran, one at a time and light: the remake into `scratchpad/k5_partR_handover/tree` and its `diff -r`;
  `test_ragged_sequences` there (`-n 2`); the store node on `tttt`; `reach_trace.py` on both environments; M16 by
  `mutants_R.py` on that copy (restored). Nothing is running. The working tree is part R on part S's commit,
  uncommitted; no file under `t3toolbox/`, `tests/`, `docs/`, `examples/` or `k5/steps/` was changed by this writer.

---

*Added by the orchestrator (2026-12-04, 06:27 CT):* the slow tier's and the floor's logs, which existed only in the
closer's scratch folder, are kept as `k5/partR_records/slow_and_floor_logs.tar.gz` (the folders `slow/` and
`floor/`), so that their counts can be read from the logs themselves.
