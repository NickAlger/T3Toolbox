# K5 part T: progress (the part T implementer, 2026-12-03)

Scripts on a scratch copy only; nothing on the working tree. Base: `HEAD` (`git diff 614676f9 HEAD --stat -- t3toolbox
tests` is empty: K4's library and tests). Scratch: `scratchpad/k5_partT/` (`tree`, `run.sh NAME FILE...` runs files
alone `-v -n 2` and tallies them node by node against `k4/partR_after_review_suite_v.log.gz`, the suite log of this
library and tests, with `cmp.py`, k1/tally.py's reader). Remake: `k5/steps/remake.sh` + the steps below, in order.

**Steps, in order:** `T_derivative_data T_sampling_uniform T_engine_data_space T_sampling_functions T_sampling_typed T_transposes_typed T_uniform_probing T_dispatch T_least_squares_oracle T_oracle_data_space T_fits T_fitting T_padded_start T_uniform_curvature T_curvature T_uniform_fitting T_data_preparation T_jax_absent T_imports T_kp_slack`

Classes (`k5/red_protoT.txt`, the design's record run with R's prototype and the shim): ENG = a ragged sample, `y`, held
`c` handed to the uniform engine or a twin; NAME = a name K5 deletes (`is_packed`, `pack_if_ragged`, `pack_sample`,
`ut3_operations.pack_vectors` / `unpack_vectors`) used as a tool, not as the subject (the shim's class: most such
nodes are not red in `red_protoT.txt` because the shim repointed them); PB = `pack_batch` given a batch packed
already; SC = ragged scales to `ut3_unscale_coordinates`; R = left for part R (the subject changes).

| file (step) | red nodes of the work list, by class | where converted | left for S/R | single file before → after |
|---|---|---|---|---|
| `tests/_derivative_data.py` (`T_derivative_data`) | none its own; NAME (`_scale`'s `is_packed`, reached by every derivative fit of a probe kind) | `packing.form_of(value) == 'packed'` | | run with its users (the suite) |
| `tests/test_sampling_uniform.py` (`T_sampling_uniform`) | NAME: `UniformCase` (2 sites, every uniform node of the file); R: `test_a_ragged_sample_is_packed_by_the_engine` (ENG, subject), `test_pack_vectors_with_jet_axes` (subject `pack_if_ragged`), `test_a_size_1_C_on_one_supercore` (E11 words) | the packer `packing.pack_vectors` where the case is made; the two R nodes' own uses of the re-export also repointed (converted in part) | the 3 R nodes | 15 passed, 2,619 subtests → 15 passed, 2,619; 0 nodes differ |
| `tests/test_engine_data_space.py` (`T_engine_data_space`) | ENG 7: `test_a_packed_object_has_the_edge_N`, `TestAZeroWeightDeletesASample`, the five of `TestTheUniformEdgeOfOne` | where made (the edge-N test: every user uniform); at the call (the zero-weight test: a packer per layout; the edge-of-one class: `uniform_sample`, and `y` beside a packed full weight) | 4 converted in part, their subject rows R's: `test_y_and_the_weight_constant_over_the_edge`, `test_mixed_edges`, `test_modes_with_different_size_1_axes`, `test_finite_junk_...` (a ragged `y`/full weight to the uniform engine is their subject: E3/E4 under K5; measured on TP) | 16 passed, 406 → 16, 406; 0 differ. TP: 4 red, exactly those rows |
| `tests/test_sampling_functions.py` (`T_sampling_functions`) | ENG 3: `test_a_core_axis_of_size_one_raises`, `TestTheUniformTwins` x2; NAME: `packed_with_garbage` | the helper: `packing.pack_vectors`; the core-size test at the call (`xu.N`) | the twins' 2 nodes not converted (their `'ragged'` rows test the mirror itself: departure from the design's class, K4's precedent); the core-size test R's for E12's words (it now reaches its subject) | 22 passed, 318 → 22, 318; 0 differ. TP: 3 red, those |
| `tests/test_sampling_typed.py` (`T_sampling_typed`) | ENG 2: `test_the_input_law_on_all_36`, `test_the_jet_law_on_the_24_with_jets` (the table's 3 backend uniform rows) | at the call, in the table (`_packed` to `max(SHAPE)`; a probe result `_unpacked` with `packing.unpack_vectors(z, SHAPE)`) | none | with the next: 19 passed, 709 → 19, 709; 0 differ. TP: green |
| `tests/test_transposes_typed.py` (`T_transposes_typed`) | ENG 2: `TestTheInputLaw.test_all_42`, `TestTheJetLaw.test_the_24_with_jets` (3 backend uniform rows: sample and probe `c`) | at the call, in the table (`_packed`) | none | (above) |
| `tests/test_uniform_probing.py` (`T_uniform_probing`) | ENG 2: `TestTransposeOutputHygiene.test_tangent_transposes`, `.test_corewise_transposes` | at the call: the wrappers take the object's `N` (`uframe.N`, `xu.N`) and give the uniform faces the packed `ww` and probe `z` (the ragged faces keep the ragged ones) | none | 35 passed, 418 → 35, 418; 0 differ. TP: green |
| `tests/test_dispatch.py` (`T_dispatch`) | ENG 4: `test_jit_the_sampling_functions`, `test_jit_plain_kind_two_holes`, `TestJetDtypeUnderX64.test_float32_in_float32_out`, `TestCurvatureJvpOracle.test_uniform_probe_two_hole_at_jets_...`; SC 1: `test_jit_ut3_unscale_coordinates` | at the call, outside every trace (packed jax arrays as jit arguments or closed-over constants; the float32 test packs before its cast); the jvp test where made (every user uniform) | none | the 5 nodes alone: 5 passed, 71 → 5, 71; 0 differ. TP: green. The file whole: in the suite run |
| `tests/test_least_squares_oracle.py` (`T_least_squares_oracle`) | ENG 1: `test_computed_names_is_what_the_engine_runs`; NAME: `is_packed` in `test_the_uniform_layout_after_pack_batch` | at the call: a batch per layout, the uniform one `pack_batch(b, 6)` (one draw, as before); `packing.form_of(...) == 'packed'` | none | 19 passed, 293 → 19, 293; 0 differ. TP: green |
| `tests/test_oracle_data_space.py` (`T_oracle_data_space`) | NAME: the import of `pack_vectors` from `ut3_operations` (used by `TestTake`); PB 1 (`test_pack_batch_packs_the_weight_by_the_rule_of_y`); R 1 (`test_the_engine_s_rule_...`) | the import repointed to `packing` | 2: the PB node is NOT converted (its `again = pack_batch(packed)` lines test the keeping itself: departure from the design's class), the engine-rule node is R's by the design | 15 passed, 349 → 15, 349; 0 differ. TP: 2 red, those |
| `tests/_fits.py` (`T_fits`) | none its own; PB through the harness: `backend/test_optimizers::TestOracleSeam::test_point_data_reads_garbage_padding_as_nothing` (its entries rows: `uniform` packs a batch whose index is one array already) | `uniform` packs a batch only when its sample is ragged (`frontend_batch`'s rule; today the same batch) | none | with the next: `test_fitting` + `backend/test_optimizers`: 120 nodes (119 passed, 1 skipped), 596 → the same; 0 differ. TP: green |
| `tests/test_fitting.py` (`T_fitting`) | PB 2: `test_matches_backend_local_model`, `test_plain_kinds_match_the_backend_exact_local_model` (entries rows, through `_backend_model`) | `_backend_model` packs only a ragged-sample batch | none | (above) |
| `tests/test_ragged_sequences.py` (no step) | PB 1: `TestTheBatchReadsAnIndexInItsForm.test_ragged_and_packed`; R 1: `TestTheRefusals.test_the_table` (D5's words) | not converted: its `assertIs(pack_batch(packed).sample, ...)` tests the keeping itself (departure from the design's class) | both nodes | unchanged |
| `tests/backend/test_padded_start.py` (`T_padded_start`) | ENG 1: `TestThePaddedFrameCenters.test_consistent_and_reproducing_x0` | at the call (the dense reference reads the same `ww`), to `frame[0].shape[-1]` | none | 37 passed, 1,380 → 37, 1,380; 0 differ. TP: green |
| `tests/backend/test_uniform_curvature.py` (`T_uniform_curvature`) | ENG 1: `TestUniformPlainKindsTwoHole.test_per_element_vs_ragged`; NAME: its dirty call's `pack_if_ragged` | at the call (the ragged two-hole reads the same `s`, `z`), to `uframe[0].shape[-1]`; the dirty call's packer `packing.pack_vectors` | none | 45 (43 passed, 2 skipped: the slow tier), 286 → the same; 0 differ. TP: green. The slow tier not run here |
| `tests/backend/test_curvature.py` (`T_curvature`) | NAME 1: `TestPlainKindsTwoHole.test_uniform_supercores` (`u3o.pack_vectors`) | the local import and two calls repointed to `packing` | none | 76 passed, 668 → 76, 668; 0 differ. TP: green |
| `tests/backend/test_uniform_fitting.py` (`T_uniform_fitting`) | NAME 3: `TestUniformSamplingTakesPackedVectors` x3 (`uops.pack_vectors` makes their bare-array case); R 1: `TestPackSampleAndData.test_the_forms` (subject `pack_sample`) | the three calls and the import repointed to `packing` | the R node | 19 passed, 16 → 19, 16; 0 differ. TP: 1 red, the R node |
| `tests/test_data_preparation.py` (`T_data_preparation`) | SC 2: `test_equal_to_ragged_on_real_parts_...`, `test_the_method_equals_the_function_and_the_ragged_method`; R 1: `test_packed_scales_are_the_ragged_ones` | at the call (the ragged reference reads the same scales), to `data[0].shape[-1]` / `ux.N` | the R node | 29 passed, 147 → 29, 147; 0 differ. TP: 1 red, the R node |
| `tests/test_jax_absent.py` (`T_jax_absent`) | SC 1: `test_jets_the_checkers_and_data_preparation_run_without_jax` (the subprocess script) | at the call, in the script string (`packing.pack_vectors(scales, N=ux.N)`) | none | 5 passed → 5; 0 differ. TP: green |
| `tests/test_data_metric.py`, `tests/test_jets.py`, `tests/test_optimizers_frontend.py`, `tests/test_frontend_sampling.py` (`T_imports`) | NAME: `pack_vectors` imported from `ut3_operations` (6 local imports; `ut3o.pack_vectors` once); R 1: `test_frontend_sampling::TestTheChecks::test_a_malformed_sample_raises` (E14's words) | the imports repointed to `packing` | the R node | the first three files: 50 passed, 622 → the same; `TestTheTranslation.test_a_packed_old_probe_dataset_...` alone: 1, 2 → the same; 0 differ. TP: 1 red, the R node |
| `tests/test_sampling_uniform.py` again (`T_kp_slack`) | new: `TestKpAtTTSlack` for apply and entries (§5.1 item 6) | `TestKpAtTTSlack` reads `KIND, ORDER, F_IN` (probe's, unchanged nodes); `TestKpAtTTSlackApply` (3 nodes), `TestKpAtTTSlackEntries` (2 nodes: the second control `= None`, not collected: nothing to remove) | none | 15 → 20 passed, 2,619 subtests; 5 new nodes, the 15 unchanged. TP: the 5 green |

## The 48 nodes of the design's record run, by what part T did

| what | nodes | which |
|---|---|---|
| converted (green on today's library and on TP, the prototype library) | 27 | ENG 16 (`test_engine_data_space` 3, `test_sampling_typed` 2, `test_transposes_typed` 2, `test_uniform_probing` 2, `test_dispatch` 4, `test_least_squares_oracle` 1, `backend/test_padded_start` 1, `backend/test_uniform_curvature` 1); NAME 4 (`backend/test_uniform_fitting` 3, `backend/test_curvature` 1); PB 3 (`test_fitting` 2; `backend/test_optimizers` 1 through `_fits.uniform`); SC 3 (`test_data_preparation` 2, `test_dispatch` 1); jax_absent's script 1 |
| converted in part, left for R (their call forms converted; rows whose subject K5 changes stay red on TP) | 5 | `test_engine_data_space::TestTheUniformEdgeOfOne` x4 (rows of a ragged y / full weight on the uniform engine: E3/E4); `test_sampling_functions::test_a_core_axis_of_size_one_raises` (E12's words, reached once the sample is packed) |
| not converted, left for R (their subject is the old form: a ragged sample mirrored, a packed batch kept) | 4 | `test_sampling_functions::TestTheUniformTwins` x2; `test_oracle_data_space::test_pack_batch_packs_the_weight_by_the_rule_of_y`; `test_ragged_sequences::test_ragged_and_packed` |
| the design's part R | 12 | `test_sampling_uniform` 3 (two with their tools repointed), `test_oracle_data_space` 1, `backend/test_uniform_fitting` 1, `test_data_preparation` 1, `test_frontend_sampling` 1, `test_packing` 1, `test_import_graph` 1, `test_sampling_graph` 1, `test_sampling_apply` 1, `test_ragged_sequences` 1 |

So **21 nodes are left for R** (`partT_LEFT_FOR_PARTS_S_AND_R.txt`), against the design's 15 (its own table counts 12 R and 36 T,
not 15 and 33). The 9 more: 5 whose subject the design's run could not see (E1 on the sample masked the rows of a
ragged `y` and E12's words), and 4 the design classed T whose subject is the old form itself (the coordinator's and the
reviewer's rule: K4 part T's `test_the_uniform_classes` precedent).

Beyond the red list (the design's shim class: uses of the deleted names as tools, not red in its record run because the
shim repointed them): `tests/_derivative_data.py` (`is_packed`), `test_sampling_uniform`'s `UniformCase` (2 sites) and
its two R nodes' tools, `test_least_squares_oracle` (`is_packed`), `test_oracle_data_space`'s import, the dirty call of
`backend/test_uniform_curvature`, `test_data_metric` (3 imports), `test_jets` (2), `test_optimizers_frontend` (1),
`test_frontend_sampling` (1). After part T no test uses `pack_if_ragged`, `is_packed`, `pack_sample` or
`ut3_operations.pack_vectors` / `unpack_vectors` but the R subjects (`test_packing`'s re-export identities,
`test_sampling_uniform`'s `pack_if_ragged` line, `test_uniform_fitting`'s `pack_sample` rows).

New: `TestKpAtTTSlackApply` (3 nodes), `TestKpAtTTSlackEntries` (2 nodes).

## Decisions and notes

- **Departure from the design's classes (4 nodes):** `TestTheUniformTwins` x2, the two `pack_batch(packed)` keepers. Not
  converted: converting would make their ragged rows duplicates of the packed ones, or their keeping lines a test of
  nothing; they become refusal rows in R. The coordinator's message (2026-12-03, from part T's reviewer) asks exactly
  this: no subtest whose label names the ragged form on the uniform backend is converted (also left as they are:
  `test_engine_data_space`'s `('uniform', list)` rows and its `'ragged in'` row), so the tally by label is unchanged.
- **Harnesses:** `_derivative_data._scale` reads the form by `packing.form_of`; `_fits.uniform` and
  `test_fitting._backend_model` pack a batch only when its sample is ragged (`_fits.frontend_batch`'s rule). Both pass
  an object they need not convert through unchanged, as K4's carry-over asks.
- **N:** every pack is at the object's own `N` (`frame[0].shape[-1]`, `ux.N`, `xu.N`, `uframe.N`, or the test's own
  `N`/`max(SHAPE)` where that is the frame's by construction); a wrong width would be a refusal (the packed sample's
  `d` and `N` are checked), not a silent pass.
- **For part S (predicted, not measured):** `test_data_preparation::test_equal_to_ragged_...` asserts
  `self.assertIs(out[1], given[1])` (the TT supercore as given). Decision 142 (a) makes `ut3_unscale_coordinates`
  select its TT supercore's padding, so that line changes in S; the prototype (`proto_edit*.py`) does not select it,
  so TP cannot show it.
- `typ.Any`: part T touches no signature.

## The suite on the converted copy (the one full run)

`PYTHONPATH=<copy> python -B -m pytest tests/ -v -n 2 -p no:cacheprovider` on `remake.sh` + the 20 steps (the copy's
`t3toolbox/` identical to `HEAD`'s, checked with `diff -r`; the remade tree identical to the one the files were run on):
**1,996 passed, 5 skipped, 1 xfailed, 92,294 subtests passed, 0 failed** (36:35; log `k5/partT_suite_v.log.gz`).
Against the base (`k4/partR_after_review_suite_v.log.gz`: 1,991 passed, 5 skipped, 1 xfailed, 92,294 subtests; `git
diff 614676f9 HEAD --stat -- t3toolbox tests` empty), `k1/tally.py` (`k5/partT_tally_base_vs_T.txt`): **1,997 nodes →
2,002; 5 nodes differ, the 5 new `TestKpAtTTSlack{Apply,Entries}` nodes; every base node the same outcome and subtest
count.** By label (node, outcome, subtest label): 92,266 labelled rows in each log, **0 differ**.

**Since run (part T on the working tree, `K5_partT_HANDOVER.md` §3):** the steps applied to the working tree (`tests/`, `t3toolbox/` identical to the copy); the prototype library r2 with the converted tests over the whole suite (22 red: the list's 21 and part S's one, none else, all 2,002 nodes ran); the slow tier (52 passed, 13,076 subtests); the floor (26 files, all passed). Formerly not run: the shim over the whole suite (the
left list was recorded file by file over TP, the prototype library, for every file part T changed); the floor; the
slow tier (`backend/test_uniform_curvature.py` changed: its 2 slow nodes were skipped here).

Reproduce: `cd k5/steps && TREE=<dir> ./remake.sh T_derivative_data T_sampling_uniform T_engine_data_space
T_sampling_functions T_sampling_typed T_transposes_typed T_uniform_probing T_dispatch T_least_squares_oracle
T_oracle_data_space T_fits T_fitting T_padded_start T_uniform_curvature T_curvature T_uniform_fitting
T_data_preparation T_jax_absent T_imports T_kp_slack` (`T_kp_slack` after `T_sampling_uniform`). `remake.sh` now requires `TREE=`.
