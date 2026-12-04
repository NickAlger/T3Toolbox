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
