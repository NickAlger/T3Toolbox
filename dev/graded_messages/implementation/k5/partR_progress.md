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
