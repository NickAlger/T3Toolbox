# K5 part R: progress (the part R implementer, 2026-12-03)

Scripts on a scratch copy only; nothing on the working tree. Base: `HEAD` (`44642101`; library and tests K4's
`614676f9`). Scratch `scratchpad/k5_partR_build/`: `tree` (`TREE=... k5/steps/remake.sh <T steps> S1 S2 S3_tests R1
...`, then `git init` there so each step's diff reads), `run.sh LOG FILE...` (pytest on the copy, `-n 2`, `python -B`),
`logs/`. Build notes: `../K5_partR_BUILD_NOTES.md`.

**Steps, in order (after part T's 20 and part S's 3):** `R1 R2 R3 R4 R5_tests` (`remake.sh`'s comment says so)

| step | state | light runs on the copy |
|---|---|---|
| R1 the engine | built | imports; module doctests of `sampling_variables`, `packing` pass; `test_engine_data_space`, `test_sampling_uniform`, `test_sampling_functions`, `test_ragged_sequences`, `test_sampling_graph`, `test_sampling_apply`, `test_frontend_sampling`, `test_sampling_variables` (`logs/R1_engine.log`): 52 failed (subtests and nodes), 147 passed; every failure one of part T's left nodes, by its subject (E1 ragged rows of the twins' test, E3/E4 rows of `TestTheUniformEdgeOfOne`, E11, E12 regex, E6 x2, D5's table words, E14's words), **but one**: `test_sampling_variables::TestDeclaredJetSizes::test_the_shapes_are_those_of_the_table`, red on T+S already (build notes F-R1: part S's) |
| R2 the twins | built | module doctests of `ut3_sampling` (the Hessian's example converted), `utv_sampling` pass; smoke: a ragged point T1, ragged `ww` E1, packed `ww` gives the ragged twin's values unpacked, `ut3_full_sum` the dense sum |
| R3 the rest of the library, the deletions | built | module doctests of `data_preparation` (its example converted), `uniform_fitting` (the new B1 example), `fitting`, `ut3_operations`, `uniform_tucker_tensor_train`, `uniform_manifold`, `optimizers` pass; smoke (by hand): S1, S2 (ragged; `PackedVectors`), S3, B1, B2 (probe; entries), a probe batch of `y` alone packs to `y`'s width, O1, O2, W1 in the prose's words; the scan of `t3toolbox/` for the deleted names: none (tests: 3 files, step R5; pages: step R4) |
| R4 the pages | built | `docs/uniform_equivalence_contract.md`, `naming_conventions.md`, `glossary.md` doctested (`python -m doctest`): pass; no "packedness" left in `docs/` or `t3toolbox/` |
| R5 the tests | built | every touched or new test file alone, `-n 2` (`logs/R5_files.txt`): `test_ragged_sequences` 36 (998 subtests; `TestTheUniformBackend` 16 nodes), `test_engine_data_space` 16, `test_sampling_functions` 22, `test_oracle_data_space` 15, `backend/test_uniform_fitting` 22, `test_frontend_sampling` 12, `test_sampling_graph` 26, `test_sampling_apply` 13, `test_packing` 41, `test_import_graph` 10, `test_data_preparation` 30 (after its U6 row was converted to S3's words: a node part T's list did not have), `test_least_squares_oracle` 19, `test_sampling_typed` 14, `test_transposes_typed` 5, `test_uniform_probing` 35, `test_sampling_uniform` 27 (+2 slow skipped): all pass, **but** `test_sampling_variables::TestDeclaredJetSizes::test_the_shapes_are_those_of_the_table` (part S's, build notes F-R1). Scans: the deleted names nowhere in `t3toolbox/`, `tests/`, `docs/`, `examples/` (but the absence tests and a test name); `text_scan.py` on the copy: 32 lines, 25 of the design's record (kept or P19/K7) and 7 new, each the prose's own new text matched by the scan's words (`logs/text_scan_R.txt`) |

**More single files on R1 to R5** (`logs/R5_more.txt`, one at a time, `-n 2`): `test_jax_absent` 5, `test_fitting` 43,
`backend/test_optimizers` 76 (+1 skipped), `test_optimizers_frontend` 67, `test_dispatch` 111 (908 subtests, 22 min):
all pass. Nothing left running.

## The closer (2026-12-04; job 1 on a scratch copy, nothing on the working tree)

Scratch `scratchpad/k5_partR_close/`: `treeS` (`BASE=31bd509d remake.sh S1 S2 S3_tests`, identical to the working
tree's `t3toolbox/`, `tests/`, `docs/`, `examples/` but `docs/make.bat`'s line ends), `tree` (+ R1 to R7),
`tree_R5`, `tree_R6` (the chain stopped there), `scripts/`, `logs/`.
- Part S's final steps (C-1 to C-3): R1 to R5_tests apply on them unchanged (every replacement found once).
- **Fixed in a step:** `stepR3.py` kept the comment column of `scales_dN = _selected(scales, ...)` (it moved 3 left).
- **New:** `stepR6.py` (prose §1's annotations of the data-space steps); `stepR7.py` + `new_tests/partR_closer.py.txt`
  (what part S handed to R: `ut3_unscale_coordinates`' rows S4, S5 (prose §0, marked as the closer's); `_core_shapes`'
  sequence branch dropped; the corrected reason for "select, then cast" in the engine's texts (prose §3, marked);
  tests: S4/S5, a `PackedVectors` through the twins (E1, E5), a number as the sample or a held `Jp` (151 (a))).
  `remake.sh`'s comment: R1 R2 R3 R4 R5_tests R6 R7.
- **Then:** `stepR8_item5.py` (the design's test item 5, unbuilt); `stepR5_tests.py` converts `test_packed_frontend`'s
  U6 row (red on the full chain: found by the per-file run). `tree_final` = `BASE=31bd509d remake.sh S1 S2 S3_tests R1
  R2 R3 R4 R5_tests R6 R7 R8_item5`. Light runs all green (build notes §4); mutants 53/53; battery bitwise; gate flat.
- **Decision 152 (job 1 accepted):** C-R1, C-R2, C-R4 accepted (prose §1's `_with_K` line marked as the closer's);
  C-R3: the table's behaviour stands (a Python float: the reader's `TypeError`; a 0-d array: the engine's
  `ValueError`): part R narrows decision 151 (a) to the 0-d array; the handover says so, and says that M13's kill is
  the warning (as part S's cast test). Job 2 waits for the word; nothing heavy until then.
- **Decision 155:** R7 keeps the branch dropped; build notes §4 (b) corrected with the trace (`k5/reach_trace.py`);
  `new_tests/partR_closer.py.txt` gains `test_a_store_given_as_a_sequence_of_cores` (K7: a store's container refusal).
  The R steps apply from `BASE=8f420e40`; `tree_final` remade from it.
- **Light reruns after 155** (`tree_final` from `8f420e40`): the 27 test files naming `sampling_variables` (but
  `test_dispatch`), each alone, `-n 2`: all pass (`logs/files_155.txt`); the gate tool at `d = 3, 5, 8`: 0 of 16
  growing, compiled and traced.

## Job 2 (the closer, 2026-12-04; part S committed as `8f420e40`)
- **On the working tree:** `R1 R2 R3 R4 R5_tests R6 R7 R8_item5` applied (each step script with the repository root);
  `diff -r` of `t3toolbox/`, `tests/`, `docs/`, `examples/` against `tree_final` (= `BASE=8f420e40 remake.sh` of the
  same steps): empty. `remake.sh`'s comment names them.
- **The suite:** `pytest tests/ -v -n 2 -p no:cacheprovider` (python -B, detached), log `job2/suite_v.log`.
- **Static evidence (on the working tree; records in `k5/partR_records/`):**
  - surface (`k5/surface_and_imports.py BEFORE AFTER`, `__all__` by `ast`, treeS = `8f420e40`'s library): added
    `sampling_variables.frame_padded_width`; removed `uniform_fitting.pack_sample`, `ut3_operations.is_packed`,
    `pack_if_ragged`, `pack_vectors`, `unpack_vectors`. Nothing else.
  - import edges 382 -> 376: `data_preparation` and `optimizers` -> `packing` added; `ut3_operations` dropped by
    `data_preparation`, `fitting`, `sampling_variables`, `uniform_fitting`, `ut3_sampling`, `utv_sampling`,
    `optimizers`; `ut3_operations` -> `packing` gone (the re-export).
  - `k1/any_table.py --base 8f420e40`: 9 `typ.Any`s left in the signatures part R touched (`_packed_refusal_end`'s
    `value`; the refuser's six; `computed_names`' `sample`; the engine's return `typ.Tuple[typ.Any, ...]`).
  - `k1/kept_text_check.py 8f420e40`: every changed statement is part R's (the list in `kept_text.txt`).
  - `k5/text_scan.py`: 32 lines, the builder's record but for the two lines of the engine's "Junk" paragraph
    re-flowed by R7's sentence.
  - `sigscan.py` (part S's closer's): changed signatures are the added and removed private readers and
    `frame_padded_width`; every call of them in the library matches its signature.
- **R9 (the build reviewer's preparation, three points; tests and prose only):** `stepR9.py` +
  `new_tests/partR_review_prep.py.txt`: `test_each_twin_refuses_each_of_its_per_mode_arguments` (every argument of the
  19 twins beyond the point and the sample, ragged and alone: 18 rows; with T1 (19) and E1/E2 (18) every refusable
  argument is covered: the scan is the test's table, read against each twin's signature); the reviewer's survivor
  is `mutants_R.py`'s M16, killed on R9 (no such test before). `TestTheTwinsWithJunk`: `ut3_full_sum` with the junk
  (measured: one engine call; `inf`/`nan` in its point's padding give the clean sum), its docstring corrected. Prose
  §0's "Unchanged" paragraph: which words change on the ragged layout (the rules stated once), marked; measured by
  `scratchpad/.../scripts/ragged_words.py` on both trees. On a copy (`tree_R9`): the two classes pass (22 nodes).
  To apply to the working tree after the suite.
- **The suite (R1 to R8_item5 on the working tree):** `2033 passed, 7 skipped, 1 xfailed, 1 warning, 95183
  subtests passed in 2130.75s`; no red node (`k5/partR_suite_v.log.gz`). Tally against part S's
  (`k1/tally.py`, `k5/partR_records/tally_S_vs_R.txt`): 2,014 -> 2,041 nodes, 40 differ, each part R's:
  - new: `TestTheUniformBackend` 24 nodes (the table, the twins, S4/S5, the closer's (e), (f), the stores);
    `TestPackBatchPacksARaggedBatchOnce` 3 (item 9); `test_import_graph`'s
    `test_the_uniform_sampling_backend_does_not_import_ut3_operations`; `TestTheOraclesOwnSums::test_inf_and_nan_
    in_the_padding_reach_no_query` and `TestTheTwinsWithJunk` (item 5, R8); `TestABackendUsersWalk::
    test_check_pack_sample_unpack` (the walk); `TestTheModule::test_the_packers_are_not_re_exported`.
  - gone with their subject: `TestTheModule::test_the_re_exports_are_the_same_functions`; renamed:
    `TestPackedJets::test_a_ragged_sample_is_packed_by_the_engine` -> `..._is_refused_naming_the_packer` (§5.2).
  - fewer subtests, their uniform-ragged rows gone or moved: `TestTheUniformEdgeOfOne` (3 nodes: the uniform rows of
    a ragged `y` or full weight, ragged only now: 6->4, 8->4, 4->2); `TestTheUniformTwins` (2 nodes, 13->7: the ragged
    sample rows, now `TestTheUniformBackend`'s E1/E2 rows, R-10).
  - **a slip found by the tally:** `TestTheModule::test_it_imports_only_...` and `test_no_backend_module_...` ran as
    `TestABackendUsersWalk::...` (R5_tests had put the walk's class inside `TestTheModule`): moved in R9.
- **R9 on the working tree** (`BASE=8f420e40 remake.sh R1 ... R9` = the working tree, `diff -r` empty); its three
  files alone, `-v -n 2` (`k5/partR_records/R9_test_*.log.gz`): `test_ragged_sequences` 41 passed, 1,023 subtests
  (+1 node, 18 subtests: the twins' arguments); `test_sampling_typed` 15 / 578 (`TestTheTwinsWithJunk` 18 -> 19:
  `ut3_full_sum`); `test_packing` 41 / 537 (the two tests back under `TestTheModule`, as in part S's log). The
  suite's other nodes are untouched by R9 (tests only): no second full suite.
- **The gate without its suite (on the tree with R9):** `PATH=<t3toolbox env>:$PATH run_gate.sh --detach -n 2 -l
  scratchpad/k5_partR_close/gate doctest-modules doctest-quickstart doctest-pages examples sphinx`
  (`k5/partR_records/gate_results.tsv`): doctest-modules 342 passed; quickstart 1 file, 0 failed; pages 47 files, 0
  failed; examples 14, 0 failed; Sphinx `-W` 0 warning or error lines. **The examples' printed lines** against part
  S's gate (`scratchpad/k5_partS_close/job2/gate/examples/`): identical but the timing lines (1 per example in six,
  6 in `fit_probe_display`, none in the other seven). **The three pages, rendered and read:** the vector I/O section
  ("one form per layer", the contract after unpacking, the backend user's pack with `frame_padded_width`) and "What
  the padding may hold"; the glossary's "packed vectors" entry, its link resolving to the section's id
  (`the-vector-i-o-boundary-one-form-per-layer`); the naming page's fitting line (`pack_batch`, `backend.packing`).
  `frame_padded_width` has its API page; no built page names a deleted name (`pack_if_ragged`, `is_packed`,
  `pack_sample`, `ut3_operations.pack_vectors`), and no `:py:` role names one in the sources. Sphinx output deleted.

## For the handover's writer (`K5_partR_HANDOVER.md`, in the form of `K4_partR_HANDOVER.md`)

**Steps and reproduction.** Part R = `R1 R2 R3 R4 R5_tests R6 R7 R8_item5 R9`, from part S's commit:
`cd dev/graded_messages/implementation/k5/steps && BASE=8f420e40 TREE=<dir> ./remake.sh R1 R2 R3 R4 R5_tests R6 R7
R8_item5 R9` (`remake.sh`'s comment). On the working tree (uncommitted): exactly that (`diff -r` empty, checked after
R9). By whom: R1 to R5_tests the builder (`K5_partR_BUILD_NOTES.md` §1 to §3); R6, R7, R8_item5, R9 and the fixes in
R2, R3, R5_tests the closer (§4 there; this file's "The closer" and "Job 2"). New test texts:
`steps/new_tests/partR_uniform_backend.py.txt` (builder), `partR_closer.py.txt` (R7), `partR_item5_twins.py.txt`,
`partR_item5_oracle.py.txt` (R8), `partR_review_prep.py.txt` (R9).

**Where the evidence is** (`k5/` unless said):
- the suite and its tally: `partR_suite_v.log.gz`, `partR_records/tally_S_vs_R.txt` (this file, "Job 2": the 40
  differences explained); R9's three files: `partR_records/R9_test_*.log.gz`.
- the gate: `partR_records/gate_results.tsv` and this file (examples against part S, the pages read).
- the gate (without its suite), the slow tier and the floor: this file, "Job 2", the entries "The gate without its
  suite", "The slow tier" and "The floor" (after this section), and decision 156's entry below them (logs in
  `scratchpad/k5_partR_close/job2/`, the gate's in `scratchpad/k5_partR_close/gate/`).
- the refusal table: `tests/test_ragged_sequences.py::TestTheUniformBackend` (every row of prose §0, the words before
  the first `;` exactly, each named fix run; R9's row through every twin's arguments); the build reviewer's tools ran
  it 150 of 150 rows whole and under `jit`.
- mutants: `mutants_R.py`, record `mutants_R_record.txt` (53 of 53 on `tree_final` before R9; M16, the reviewer's
  survivor, killed by R9's test: this file, "R9").
- released rows: `released_rows.py` (B23, B24 added), `released_rows_records_R.txt`.
- battery (values against part S: 1,384 + 380 arrays, all bitwise), gate tool (`d = 3, 5, 8`, 0 of 16 growing on
  both counts): `K5_partR_BUILD_NOTES.md` §4, this file.
- surface, import graph, `typ.Any`s, kept text, text scan, signatures: `partR_records/` (`surface_and_imports.txt`,
  `any_table.txt`, `kept_text.txt`, `text_scan.txt`, `sigscan.txt`), tool `surface_and_imports.py`.
- the store paths: `reach_trace.py` and its table in build notes §4 (b) (decision 155).

**Departures and decisions to list** (decisions 148, 152, 155; build notes §1 R-1 to R-10 and §4): the 19 twins (not
17); six texts the prose did not cover (R-2); E7's two endings (R-3); the engine's own adapter `_check_data_space`
(R-4); `pack_batch`'s `<given>` (R-5); O2 as the engine's reader (R-6); `jets` not imported as a module (R-8); pages
without roles (R-9); the twins' test keeps its packed rows (R-10); C-R1 (item 5 built by the closer); **C-R2: M13 is
equal in value; its kill is the warning** (the oracle test runs with warnings as errors and a `0` beside an `inf`),
as part S says of the cast; **C-R3: part R narrows decision 151 (a)** to the 0-d array (a Python float is not an
array: the reader's `TypeError`; a 0-d array the engine's `ValueError`), pinned by
`test_a_number_as_the_sample_or_a_held_Jp`; C-R4 (`_with_K` `typ.Optional[RaggedOrPacked]`, the prose line marked);
rows S4 and S5 (added, marked in prose §0, for the reviewer to judge as texts); decision 155 (the branch dropped, the
store paths traced, pinned). **The rules stated once** (`y`, the full weight) raise without the `sampling_variables:`
prefix, on both layouts, by the prose's own words ("The rules stated once", prose §0): not a slip.

**Left to later slices, by name:**
- K7: refusing a uniform frame's store (or a point's core) given as a sequence, by its container (a `TypeError`
  naming the store; today padded slices run and ragged cores get numpy's `ValueError` in `_read_setting`; pinned by
  `test_a_store_given_as_a_sequence_of_cores`); a ragged store on a uniform frame errors with numpy's exception, whose
  type varies by numpy generation (`ValueError` from numpy 1.24, `IndexError` on 1.22: decision 156); the hostile default of the test helpers (design §5.1, "left for
  K7"; `TestKpAtTTSlack`'s controls keep finite junk).
- K7 or P19: E7's second ending ("an apply or entries c has no mode axis: its .array is not one either") is also
  what a probe kind's held `f` or a sum is told: the signed-off table's words, a wording to look at.
- K6 (design §3.9): `jets.prepare_*_derivative_data`'s and the probe metric's `PackedVectors` refusals;
  `check_coordinate_scales`' exception type. P17: the old call form's entries index given a `PackedVectors`.

**For P19** (released behaviour that changes; pages): the released rows B1 to B24 (`released_rows_records_R.txt`):
ragged input to the uniform backend refused naming the packer (B1, B3, B6, B7, B9 to B16, B23); the three names gone
(`ut3_operations.pack_vectors`, `unpack_vectors`, `is_packed`, `pack_if_ragged`, `uniform_fitting.pack_sample`:
`AttributeError`; their homes `packing.*`, `uniform_fitting.pack_batch`); B23, the released silent wrong answer
closed; B24, what stays a stated precondition (a packed array of other widths). From the build reviewer: a 2026.5.0
transpose call with `c` first now gets `frame_form`'s `ValueError` where part S gave `pack_vectors`' `TypeError`.
The words of `y`, the full weight and the block weight change on the ragged layout too (prose §0, "Unchanged",
corrected and marked: the old and new words listed there). The project guide's slow-tier command must gain
`tests/test_sampling_uniform.py` (decision 151). The narrative pages of prose §6 (the testing note's "finite garbage",
`uniform_masks_vs_ranks.md`, the contributor notes the text scan lists as FINITE and PRODUCT).

**The `typ.Any`s** (`partR_records/any_table.txt`, `k1/any_table.py --base 8f420e40`): 9 left in the signatures part
R touched: `packing._packed_refusal_end`'s `value`; `_require_uniform_engine_arguments`' `sample`, `y`,
`full_weight`, `Vc`, `variations`, `core_directions` (a refuser takes any object in order to refuse a wrong one);
`computed_names`' `sample` (accepted and not read); the engine's return `typ.Tuple[typ.Any, ...]` (heterogeneous by
`want`). Removed: 27 (build notes §4).

**Read by nobody but the closer (say what was checked):** R6's annotations, function by function against what passes
(`_modes`, `_weighted_sum`, `Jp_norm_sq_step`, `f_step`, `r_block_sumsq_step`: read only, a tuple or list for a ragged
probe object, one array for a packed one or for apply and entries: the written union; `w_tilde_step`, `r_step`:
form in = form out, `RaggedOrPacked`; `_with_K`: returns `full_weight` placed in its form, `typ.Optional[...]` of
it; the steps' suite and doctests green, the gate flat); the signature comment columns (each param's `#` in the
column of its neighbours; a type too long for the column on its own line, its comment below in that column, as the
engine's signature; checked by reading R6's diff and by the step's 120-column assertion); the three pages (rendered
and read, above); each named fix in the refusal class, read test by test: **run and checked against the ragged
layer** for E1 (and a `PackedVectors`' `.array`), E2, E3/E4, E5 (the transpose's TT blocks), E8/E9 (`Jp` against
`tv_probe`, `t3_probe_corewise_tangent`), S1 to S3 (dense), O1 (`y_block_sumsq`), F1 (the widths); **run, no value
asserted**: T1 (the uniform object), E6/E7 (an apply `c` as one array), S4/S5 (the good parts), B1/B2 (the packed
`y`'s shape); **no fix to run** (the refusal only): E10 (`Vc`), E11 to E14 (`ValueError`s of shape), O2 (the
engine's E1/E2 through the oracle), W1, R9's per-argument rows (their packed forms run for the probe Hessian and
`utv_probe` only).
- **The slow tier (on the tree with R9), serially, each file alone** (`T3TOOLBOX_SLOW_TESTS=1 pytest FILE -v`; logs
  `scratchpad/k5_partR_close/job2/slow/`): `test_oracle_sweep` 7 passed, 12,790 subtests (2 warnings, as part S);
  `backend/test_uniform_curvature` 45 passed, 286 subtests; `test_sampling_uniform` 29 passed, 15,719 subtests. The
  same counts as part S's slow tier (`partS_evidence_record.txt`).
- **The floor (on the tree with R9)** (`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30; serially, each file alone,
  `pytest FILE -q`, no subtests plugin; logs `scratchpad/k5_partR_close/job2/floor/`): 13 of 14 files pass
  (`test_sampling_typed` 15, `test_packing` 41, `test_engine_data_space` 16, `test_sampling_functions` 22,
  `test_oracle_data_space` 16, `backend/test_uniform_fitting` 22, `test_frontend_sampling` 12, `test_sampling_graph`
  26, `test_sampling_apply` 13, `test_import_graph` 10, `test_data_preparation` 30, `test_sampling_uniform` 27 + 2
  skipped (slow), `test_packed_frontend` 44 + 1 skipped (a jax-version skip of the file's own, "this jax words a bad
  in_axes")); the program-size gate on the floor's jax: 0 of 16 growing, compiled and traced.
  **One red node on the floor, the closer's (decision 155):** `test_ragged_sequences::TestTheUniformBackend::
  test_a_store_given_as_a_sequence_of_cores` (40 passed, 1 failed). On numpy 1.22 `np.shape` of a list of ragged
  cores builds an object array of shape `(3,)` (a `VisibleDeprecationWarning`, no error), so `_read_setting`'s
  `np.shape(U)[-2]` raises an `IndexError`, where numpy >= 1.24 (CI's floor leg resolves `numpy<2` to 1.26, and the
  current leg) raises the `ValueError` the test pins. Today's behaviour for a ragged store is numpy's, and it differs
  by numpy generation. Not fixed: waiting for the orchestrator (recommendation in the report).
- **Decision 156 (the floor's red node):** the store test asserts `(ValueError, IndexError)`, its docstring saying
  which numpy raises which, that it pins "it errors and is not yet refused by the library", and that K7's refusal makes
  the type the library's own (`new_tests/partR_closer.py.txt`, step R7). `BASE=8f420e40 remake.sh R1 ... R9` = the
  working tree (`diff -r` empty). `tests/test_ragged_sequences.py` rerun alone: `t3toolbox` env 41 passed, 1,023
  subtests; `tttt` (the floor) 41 passed. The floor is now 14 of 14 files green. Nothing left running; the closer's
  part ends here: a fresh agent writes `K5_partR_HANDOVER.md` from this file.
