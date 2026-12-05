# K7 design note: the guards (junk in the padding by default; the junk-in coverage meta-test)

> **Status: revision 0 (2026-12-05, the K7 implementer, plan phase), on `graded-messages` at `126b2b90` (the library
> is K6's `e2dbba9b`; the tree clean of library changes).** Nothing under `t3toolbox/`, `tests/`, `docs/`, `examples/`
> is changed. Texts: `k7/prose_edits.md`. Working files: `k7/` (below). Runs: on scratch copies of `git archive HEAD`
> only, one test file at a time, single process, `test_dispatch.py` never whole; nothing left running.

**Sources.** `PACKING_PLAN.md` (whole; closely §1.3 G2, §3.2, §7 "K7", §8, §9, §10); `PACKING_INVESTIGATION.md` §10.9
(O6, the four guards, the prototype `packing_audit/junk_in_plugin.py` and its lesson); `PACKING_PLAN_NOTES.md` §1a
(the scope: sampling and what is downstream of it; the rest of the uniform library to the backlog);
`K_ARC_DECISIONS.md` (closely 85 (c) and 152 the exception rule, 151, 153 to 157 and 168 what is carried here, 154 and
155 a reach claim settled by a trace); `LOG.md` "K0 complete" to "K6 complete"; `K5_DESIGN_NOTE.md` §3.1 and §5.1 (the
junk matrix, `TestJunkIsNeverRead`, the cast, what K5 left to K7); `K6_DESIGN_NOTE.md` and `k6/prose_edits.md` (the
model of this note); `K_IMPLEMENTER_CARRYOVER.md`; `K_BRIEF.md`, `BRIEF.md`; `docs/contributor/testing_strategy.md`,
`docs/uniform_equivalence_contract.md`.

**Library traced first.** The engine's uniform path (`sampling_variables.sampling_variables` → `_closure_facts` →
`frame_form` → `_require_uniform_engine_arguments` → `_families` → `_read_setting` → `_check_stacks` → the entry
selection loop `:2260-2267` (`_masked`, `_mask_variable`) → the rows → the exit selection `:2288-2289`); the 19 twins
(each `_require_layout` then one engine call); the oracle (`LeastSquaresOracle.query` → `computed_names`, the engine,
`_y_metric_y_terms` → `_selected`); `ut3_unscale_coordinates` (its shape checks, then three selections); the frontend
(`UniformTuckerTensorTrain.probe` and its 13 siblings → the twins; `UT3Tangent.probe` and its 5 siblings → the
`utv_` twins; `PackedVectors`; the frontend `LeastSquaresBatch.pack`, `data_metric`, `take`; `fitting.local_model` →
`LocalModel` → `_require_at_frame`, the backend model, the oracle); the backend optimizers on a uniform start
(`newton_cg`, `gradient_descent` → the uniform geometries' `frame`, `project`, `retract` → `_uniform_additive_retraction`
on the corewise geometry); `safety.frames_equal_or_skip` and its three uniform callers. Read whole: `ut3_sampling.py`,
`utv_sampling.py`, the engine's uniform section and entry, `backend/fitting.py`'s oracle and batch, the test helpers
`tests/_fits.py`, `tests/_derivative_data.py`, `tests/_generic_twin.py`, `tests/conftest.py`, `test_sampling_uniform.py`'s
`UniformCase`.

**Working files** (`dev/graded_messages/implementation/k7/`; `reviewer_tools/` is the reviewer's, not read):

| file | what |
|---|---|
| `k7_shim.py` | the measuring plugin: `K7_MODE=build` (junk in what test code makes), `door` (junk at the mask-holders' door), `census` (record only) |
| `run_matrix.sh`, `analyze.py` | every test file but `test_dispatch.py`, one at a time, single process, junit per file; the failing nodes |
| `k7_census.py`, `run_census.sh` | today's coverage: which public entry each uniform engine call came through, with junk or not, by test |
| `downstream_probe.py` | the backend optimizers on a uniform start, with junk in the batch and in the start, against the clean call (G-2) |
| `carried_today.py`, record `carried_today_126b2b90.txt` | today's verdicts on every carried item |
| `bond_widths.py` | a frame padded unequally (`rL=3`, `rR=5`) against ragged, and the swap mutant of decision 153 |
| `mutate.py`, `mutants.sh` | one input's selection removed in the engine (and the oracle's, `ut3_unscale_coordinates`'): killed by a default, the dedicated junk tests deselected? |
| `surface.py` | the public names the meta-test enumerates (316) |
| `proto/_hostile_padding.py`, `proto/test_junk_coverage.py` | the design's drafts of the two test modules (run on scratch copies) |
| `records/` | the runs' failing-node tables and times (`build_hostile.txt`, `door_hostile.txt`, `census.txt`, `mutants.tsv`, ...) |

---

## 0. Summary

K7 makes junk in the uniform padding the default of the test suite, and makes the junk-in contract of every public
uniform name an explicit, enumerated registry, so that what K1 to K6 established cannot erode quietly.

- **How the tests make uniform objects today** (§2.1): through the library's own constructors called in test code,
  overwhelmingly (`UniformTuckerTensorTrain.from_t3` 372 lines in 42 files, `packing.pack_vectors` 125 in 21,
  `PackedVectors.pack` 117 in 14, the batches' packers about 40, the frame and tangent constructors about 70), and
  through four helpers that call those constructors (`UniformCase`, `_fits.uniform`, `_fits.frontend_batch`,
  `_derivative_data._packed`). **The plan's "the test helpers put garbage in the padding" therefore reaches the
  harness's fits in 21 files and `test_sampling_uniform.py`, and none of the direct constructor calls**: no helper
  stands between most tests and the constructors (§2.9 (a)).
- **The design** (§3.1, **for the orchestrator: O1**): a test-only plugin, `tests/_hostile_padding.py`, installed by
  `conftest.py` (as the `subTest` guard is), with two layers. *What a test makes*: a constructor called from test
  code returns junk in the padding (finite in cores, `+inf`, `-inf`, `nan` in packed data); the library calling the
  same constructor gets its zeros. *At the door of the mask-holders*: every call of the engine, of the oracle's
  `query` and of `ut3_unscale_coordinates` gets hostile junk in the padding of every input, whoever calls it. The
  padding is read by the plugin's own table, never the engine's; seeded by the test's node id. Opt-out:
  `@canonical_padding('<category>: <why>')`, three categories (canonical output, precondition, negative control).
- **Measured on a scratch copy, the whole suite but `test_dispatch.py`, file by file** (§2.2): with the first layer,
  **30 test nodes fail**: 10 assert the constructors' own zeros (canonical output: opt out), 2 test raw primitives
  under their zero-padding precondition (opt out), 4 compare padding or build their reference from the packed object
  (rewritten to read the real slots), 1 test helper finds the padding by `a == 0` (rewritten), and **13 are one
  genuine library bug (G-1)**. With
  the second layer, **5 nodes fail, all of them `TestKpAtTTSlack`'s negative controls** (they remove a mask on
  purpose; hostile junk fails their check on a `nan` instead of on the padding: the opt-out K5's F8 foresaw). **Every
  other call of a mask-holder the suite makes (41,583 uniform engine calls, 29,181 uniform oracle queries, 86
  unscalings) holds its contract with hostile junk in every input.**
- **Found in the library** (§2.3): **G-1**, the frontend `LocalModel`'s same-frame guard
  (`fitting._require_at_frame`) compares uniform frames **unmasked**, against `safety.frames_equal`'s stated contract
  and its two siblings: a trial tangent at a frame equal on its real slots and different in its padding is refused in
  safe mode. Not a silent wrong answer; a false refusal. One line, fixed in K7 (D7). **G-2**: on the uniform
  *corewise* geometry the backend optimizers return the start's padding junk in their result (real slots bitwise the
  clean run's; `_uniform_additive_retraction` documents "the result's padding is the sum of the operands'"): a
  non-canonical output downstream of sampling, from a retraction the plan puts in the backlog (**for the orchestrator:
  O3**). **G-3**: `affine_jet` and the backend batch's `data_metric` do not state the "zero padding in" precondition
  the plan says they state (two sentences).
- **The meta-test** (§3.2): enumerates 316 public names (the sampling modules' `__all__`, the public methods of the
  uniform classes, the backend batch and oracle, the local models, the uniform geometries) into seven buckets; a name in
  no bucket, or a bucket entry no longer public, fails. A junk case: the same call on inputs equal but for their
  padding, every output equal and finite, every output's padding zero by its type. The prototype runs 50 cases (the
  plan's 22 names, the two unpackers, the frontend's 20 sampling methods, `PackedVectors.unpack`, three `LocalModel` methods and
  `newton_cg` on both uniform geometries) in 1.1 s: all hold but `newton_cg` on the corewise geometry (G-2); it
  catches a name added to `ut3_sampling.__all__`; its precondition check finds G-3.
- **The mutant the brief names** (§2.5): one input's entry selection removed in the engine is killed by the default
  layers with the dedicated junk tests deselected: on nine files, **every one of the eight inputs tried dies under
  layer 2 (20 to 329 failing reports each), where without the default 6 of 8 survive**; layer 1 alone kills 6 of 8
  (it cannot see a store or a direction, which carry finite junk by the cores' contract). The exit selection's mutant
  survives both (by construction: with every input selected the outputs' padding is already zero away from TT slack),
  as it does today; `TestKpAtTTSlack` pins it, and the meta-test gets a TT-slack case so that it dies there too.
- **Carried, each decided** (§3.4): the stores' container refused in `frame_form` (four rows; **O2**, a new refusal of
  what runs today); an entries index at `W = (0,)` (it works: tests pin it); `TestKpAtTTSlack`'s negative controls
  opt out; a frame padded unequally (`rL=3`, `rR=5`) against ragged kills the swap of decision 153; the uniform
  one-hot `'w'` in the result dtype, pinned; 0/1 float masks run, pinned; E7's second ending and E8/E9's fixes with
  the frame's widths (words only); the frontend rescalings' sample members by the layer's `_is_member` (**O4**: a
  list member, which runs today, is refused as `x.probe` already refuses it).
- **Cost** (§2.6): layer 1 writes junk once per object a test makes (nothing measurable); layer 2 copies each input of
  a mask-holder call with junk in its padding: 3 to 8% of one engine call (measured), a few percent of the suite at
  most; the two whole passes took 2,504 s and 2,505 s (single process, a shared machine).
- **Against the plan** (§2.9): the plan's "test helpers" (above); its surface list misses the frontend (14 methods of
  `UniformTuckerTensorTrain`, 6 of `UT3Tangent`), `PackedVectors`, the frontend batch, the local models and the
  optimizers; its K7 is "small": the fixtures are small, the opt-outs and rewrites are about 20 test nodes, the
  meta-test's cases about 70, plus three library fixes and four carried refusal rows.

---

## 1. What K7 changes, file by file

| file | what |
|---|---|
| `tests/_hostile_padding.py` (new) | the plugin: the two layers, `canonical_padding`, the seed hook (prose §3.1; draft `k7/proto/_hostile_padding.py`) |
| `tests/conftest.py` | its docstring's second paragraph; three lines that import and install the plugin (prose §3.2) |
| `tests/test_junk_coverage.py` (new) | the meta-test: the enumeration, the buckets, the cases (prose §3.3; draft `k7/proto/test_junk_coverage.py`) |
| tests (about 20 nodes in 11 files) | the opt-outs and rewrites of §5.2; `UniformCase`'s default junk `'hostile'`; the carried tests of §5.1 |
| `backend/sampling_variables.py` | `frame_form`: the stores' containers (F1 to F4); `_check_form`: E7's ending; `_require_uniform_engine_arguments`: E8, E9 with the widths; the engine's `Raises` (prose §0, §1.1 to §1.3) |
| `fitting.py` | `_require_at_frame` masks the uniform frames before the compare (G-1); `_sample_widths` reads each member by `packing._is_member` (F5, if O4 is ruled so) (prose §1.4, §0) |
| `backend/jets.py`, `backend/fitting.py` | `affine_jet`'s and the batch's `data_metric`'s precondition sentence (G-3; prose §1.5) |
| `backend/geometry.py` | only if O3 is ruled "fix in K7": the corewise retraction's result selected |
| `docs/contributor/testing_strategy.md` | the "finite garbage" precision corrected; two new sections ("Hostile padding by default", "The junk-in coverage meta-test"); checklist item 3 (prose §2) |

---

## 2. Measured on this tree

### 2.1 How the tests make uniform objects and packed data (a scan of `tests/`, `grep -o` by call; `k7/surface.py`)

| route | call sites | files |
|---|---|---|
| `UniformTuckerTensorTrain.from_t3` | 372 | 42 |
| `UniformTuckerTensorTrain.randn` / `zeros` / `ones`; `ut3_conversions.t3_to_ut3` | 13; 4 | 4; 3 |
| `UT3Frame.from_t3frame`; `ufv_conversions.t3frame_to_ut3frame` | 23; 7 | 4; 3 |
| `UNIFORM_MANIFOLD.randn`, `UNIFORM_COREWISE.randn`; `UT3Tangent.from_t3tangent` / `zeros` | 39; 13 | |
| `packing.pack_vectors`; `PackedVectors.pack` | 125; 117 | 21; 14 |
| frontend `batch.pack()`; `uniform_fitting.pack_batch` | about 30; 16 | |
| `packing.pack_index` (no padding) | 29 | 7 |
| the helpers: `UniformCase` (junk `'finite'` by default since K5); `_fits.uniform`, `_fits.frontend_batch`, `_derivative_data` (all call the constructors above) | 22; about 310 | 3; 21 |

Hostile tests that exist (dedicated): `test_sampling_uniform.py` (`TestEquivalence`'s covering design is finite junk by
default and runs again with `'hostile'`; `TestHeld`, `TestJunkIsNeverRead`, `TestKpAtTTSlack`, `TestTheCast`), K5's
item 5 in `test_sampling_typed.py`, `test_transposes_typed.py`, `test_oracle_data_space.py`, the gradient test of
`test_dispatch.py`, `test_data_preparation.py`'s `ut3_unscale_coordinates` rows, `test_uniform_probing.py`'s six
`*_garbage_robust`, `test_packed_frontend.py`'s `junked`, `test_block_sums.py`, `backend/test_uniform_curvature.py`'s
`_dirty_*`, and about twenty older garbage tests outside sampling (`test_uniform_manifold.py`,
`test_uniform_frame_variations_format.py`, `test_sharing.py`, `backend/test_uniform_padded_frame.py`, ...).
**K5's junk matrix** (`k5/reviewer_tools/k5_junk_matrix.py`, 1,857 rows) adds what no permanent test has: junk in
*one* input at a time and in *one trailing axis* of its padding at a time, for each of the 19 twins, the oracle and
`ut3_unscale_coordinates`. K7 does not make it permanent: the door layer puts junk in every input of every call, and
`TestJunkIsNeverRead` already isolates each input of the engine; the per-axis isolation is a review tool (D10).

### 2.2 The hostile default flipped on a scratch copy (`k7_shim.py`, `run_matrix.sh`; records `records/build_hostile.txt`, `records/door_hostile.txt`)

Every test file but `test_dispatch.py` (67 files), one at a time, single process, with junk `'hostile'`: layer 1 alone
(`build`), then layer 2 alone (`door`). The tree is green without the shim (K6's gate). **Layer 1: 30 failing nodes
in 11 files. Layer 2: 5 failing nodes in 1 file.** Each failing node, why, and its disposition:

| # | node | layer | why it fails | disposition |
|---|---|---|---|---|
| 1-9 | `test_fitting.py`: `TestLocalModel::test_uniform_regularizer`; `TestUniformLayerLocalModel::test_gauged_gradient_and_self_consistency`, `::test_matches_backend_local_model`; `TestUniformBackendGeometryFromFrame::test_from_frame_is_from_point_without_the_orthogonalization`, `::test_gauss_newton_regularized_numbers_unchanged`; `TestExactLocalModel::test_derivative_kinds_match_the_backend_exact_local_model`, `::test_plain_kinds_match_the_backend_exact_local_model`, `::test_retract_is_the_geometrys_and_the_backend_models`, `::test_uniform_matches_the_backend_exact_local_model` | 1 | `ValueError: trial tangent must live at the model's frame (it is at a different frame)`: the trial tangent's frame (from `UNIFORM_MANIFOLD.randn`, junk in its padding) equals the model's on the real slots; `_require_at_frame` compares the supercores unmasked | **genuine (G-1)**: fixed in the library (prose §1.4); the nodes pass unchanged |
| 10-11 | `test_packed_frontend.py`: `TestTheLocalModel::test_a_uniform_probe_model`, `::test_apply_and_entries_models_return_arrays` | 1 | the same | G-1 |
| 12-13 | `test_oracle_sweep.py`: `TestExactHessianOracleSweep::test_full_sweep` (144 rows), `TestO2ModelOracleSweep::test_full_sweep` (248 rows) | 1 | every listed row the same `ValueError` (the uniform manifold rows) | G-1 |
| 14 | `backend/test_uniform_fitting.py::TestPackSampleAndData::test_the_forms` | 1 | asserts `pack_batch`'s zero mode padding and zero-filled jet slot | opt-out, `canonical output: pack_batch zero-pads the edge and the missing jet slot` |
| 15 | `backend/test_uniform_fitting.py::TestPackBatchPacksARaggedBatchOnce::test_the_width_and_the_packed_members` | 1 | compares `pack_batch`'s members with a hand-written zero pad | opt-out, `canonical output: pack_batch's members against a hand-written zero pad` |
| 16 | `test_oracle_data_space.py::TestPacking::test_pack_batch_packs_the_weight_by_the_rule_of_y` | 1 | the same, for `y` and the full weight | opt-out, `canonical output: ...` |
| 17-18 | `test_packed_frontend.py::TestPackedVectors::test_pack_against_hand_padding`, `::test_pack_jets_whose_sizes_differ_by_mode` | 1 | `PackedVectors.pack` against a hand-written zero pad | opt-out, `canonical output: ...` |
| 19 | `test_packed_frontend.py::TestTheFrontendBatch::test_pack_against_hand_packing_and_unpack_round_trips` | 1 | the batch's `pack()` against hand packing | opt-out, `canonical output: ...` |
| 20-21 | `test_packing.py::TestPackVectors::test_against_loops`, `::test_every_padded_slot_is_exactly_plus_zero` | 1 | `pack_vectors`' zeros (the second asserts `+0.0`) | opt-out, `canonical output: ...` |
| 22 | `test_sampling_uniform.py::TestPackedJets::test_pack_vectors_with_jet_axes` | 1 | `pack_vectors`' zero-filled jet slots and edge | opt-out, `canonical output: ...` |
| 23 | `test_data_metric.py::TestTheThreeMetrics::test_probe_ragged_and_packed_against_loops` (24 subtests) | 1 | `probe_data_metric` on a packed `r` from the test's `pack_vectors`: its subject is "zero padding in, zero out" | opt-out on the packed lines, `precondition: probe_data_metric holds no masks (zero padding in, zero out)` |
| 24 | `test_jets.py::TestTheCarriedRefusals::test_every_refusal_with_its_words_and_its_fix` (rows C3, C4, C8) | 1 | each row's named fix (`.array` passed to `probe_data_metric` / `affine_jet`) compared with its reference on whole packed arrays | opt-out around the three fixes, `precondition: probe_data_metric and affine_jet hold no masks` |
| 25 | `test_least_squares_oracle.py::TestTheBatch::test_take` | 1 | `take` of a packed batch compared with `pack_batch` of the drawn ragged batch: two objects with their own junk | **rewrite**: compare `unpack_vectors(..., shape)` of both (the real slots) |
| 26 | `test_oracle_data_space.py::TestTake::test_y_and_the_weight_against_index_loops` (16 subtests) | 1 | `take` against index loops on the same packed array, `np.array_equal` (a `nan` drawn into the result is not equal to itself) | **rewrite**: `np.array_equal(..., equal_nan=True)` (the junk is drawn faithfully; that is what `take` does) |
| 27 | `test_packed_frontend.py::TestPackedVectors::test_allclose_is_the_norm_test_on_the_real_slots` | 1 | its last line, `p.corewise_equal(PackedVectors.pack(self.y))`: `corewise_equal` compares the padding by its contract, and the two packs carry their own junk | opt-out of that line, `canonical output: two packs of the same data are corewise equal` |
| 28 | `test_packed_frontend.py::TestPackedVectors::test_jax` | 1 | `np.allclose(mapped, p.array.sum(axis=(0, 2)))`: the reference sums the whole packed array, padding included | **rewrite**: the reference from `p.unpack()` (sum of each mode's real slots) |
| 29 | `test_packed_frontend.py::TestPackedVectors::test_vmap_reads_the_structure_and_a_real_rebuild_is_checked` (4 subtests) | 1 | the same kind of reference (`s * total` over whole arrays) | **rewrite**, as 28 |
| 30 | `test_sampling_typed.py::TestTheTwinsWithJunk::test_each_twin_against_its_ragged_twin` | 1 | its helper `hostile()` finds the padding by `a == 0`, so on an input that already has junk it finds none and its own check (`inf` and `nan` present) fails | **rewrite**: the helper reads the padding off the mode sizes (`np.arange(N) >= n`), never off the values |

| 31-35 | `test_sampling_uniform.py`: `TestKpAtTTSlack`, `TestKpAtTTSlackApply` (each `::test_without_the_directions_and_exit_masks_the_padding_is_not_zero` and `::test_without_the_sample_and_exit_masks_the_padding_is_not_zero`), `TestKpAtTTSlackEntries::test_without_the_directions_and_exit_masks_the_padding_is_not_zero` | 2 | the control removes a mask (patched) and expects the check to fail with "the padding is not zero"; with `inf` and `nan` at the door the real block is `nan` and the check fails on `relative_error` first (`np.float64(nan) not less than or equal to 1e-12`) | opt-out, `negative control: the mask is removed on purpose; hostile junk would fail the check on the junk, not on the missing mask` (K5's F8); the controls keep their explicit finite junk |

**The door's census** (the record of the same run, `k7_shim.py`'s counts): of the oracle's 29,181 uniform queries
today, the stores carried junk in 90 (finite) and none non-finite, `y` in 461, the sample in 824: **about 99% of the
mask-holders' calls in the suite see zero padding today**; the dedicated junk tests are the rest. The wrapper passed
through, untouched, 38 engine calls, 25 queries and 10 unscalings that it could not read (the refusal tests'
malformed calls), so every refusal stayed the library's.

**Not reached by the runs:** `test_dispatch.py` (never run whole here; its uniform classes are jit-heavy and a tracer
is passed through untouched; its eager jax and numpy rows go through both layers: the build runs the file under the
default in part T's gate); `UniformCase`'s default (§2.7). `TestKpAtTTSlack`'s controls are reached by layer 2 (rows
31 to 35); under layer 1 they pass, since `UniformCase` writes its own finite junk.

### 2.3 The library findings, each traced

- **G-1** (`fitting.py:685-702`, `_require_at_frame`): `a, b = (frame.data[:4], p.frame.data[:4])` on the uniform
  layer, then `safety.frames_equal_or_skip(a, b)` (`safety.py:242-258`), whose contract (`:229-233`) is "callers pass
  real content only -- a padded representation (the uniform layer) masks its supercores first"; the two other uniform
  callers do (`uniform_manifold.py:262-266`, `UT3Tangent`'s guard, whose docstring `_require_at_frame` says it mirrors;
  `:821`, `stack_tangents`). Reached by every frontend `LocalModel` method taking a trial tangent on a uniform point
  (the frontend optimizers do not reach it: they hand the backend raw coordinates). The fix masks both with
  `ufv_masking.ufv_apply_frame_masks` (prose §1.4); with it, nodes 1 to 13 pass (re-run on the fixed copy:
  `test_fitting.py`, `test_packed_frontend.py`, `test_oracle_sweep.py` under layer 1: the 13 nodes pass, the 6
  others of `test_packed_frontend.py` fail as tabled; record `records/g1_rerun.txt`.
- **G-2** (`backend/geometry.py:1113-1122`, `:1205-1209`): `downstream_probe.py`, the backend `gradient_descent` and
  `newton_cg` on a uniform start (`from_t3(x0, N=7, n=4, r=4)`) for the three kinds and both geometries, with junk
  (`1e3`, `inf`, `nan`) in the packed batch and finite junk in the start: on the manifold geometry every result
  bitwise the clean run's and its padding zero (the frame's orthogonalization reads the start through its masks); on
  the corewise geometry the real slots bitwise and the stats equal, **the result's padding `1e3`**, the start's
  junk carried by `cores += variations`. Junk in the batch alone changes nothing on either. The frontend
  `UNIFORM_COREWISE.retract` (`utv_operations.utv_corewise_retract`) is the same addition. O3.
- **G-3** (`jets.py:1641-1645`, `backend/fitting.py:195-203`): the prototype meta-test's precondition check (the
  docstring must say "holds no masks ... zero padding") fails for these two and passes for `probe_data_metric`
  (`jets.py:952-953`).

### 2.4 Today's hostile coverage, by public entry (`k7_census.py`; record `records/census.txt`)

Every uniform engine call of the 66 files (41,583 calls), attributed to the outermost library function the test
called, with the tests that made them and how many of those tests gave some input junk in its padding (record
`records/census.txt`, 70 entries; the module's basename stands for the frontend and the backend alike):

| entry (what the test called) | calls | tests | tests with finite junk | with `inf`/`nan` |
|---|---|---|---|---|
| the 13 `ut3_sampling` twins | 3 to 115 each | 3 to 10 each | 1 or 2 each | 1 each (K5's item 5) |
| the 6 `utv_sampling` twins | 7 to 185 each | 6 to 9 each | 1 or 2 each | 1 each |
| `UniformTuckerTensorTrain`'s 14 sampling methods | 9 to 806 each | 1 to 14 each | 0 or 1 each (`entries`, its corewise tangent and Hessian: 0) | **0** |
| `UT3Tangent`'s 6 sampling methods | 532 to 2,379 each | 7 to 20 each | 1 to 17 each | **0** |
| the oracle's `query` (called directly) | 277 | 11 | 4 | 2 |
| `fitting.local_model` and its `LocalModel` methods | 965 (the factory) | 22 | 1 | **0** |
| the backend `local_model` and its methods | 238 (the factory) | 34 | 14 | **0** |
| `newton_cg` (backend and frontend) | 2,897 | 28 | **0** | **0** |
| `gradient_descent`, `mc_sgd`, `adam` | 197, 313, 404 | 6, 2, 1 | **0** | **0** |

So today non-finite junk reaches the engine only through the dedicated tests of the twins and of the oracle; the
frontend's methods, the local models and the optimizers, where an optimizer's or a user's own code would meet junk,
have none, and the optimizers have no junk at all. **One test passes a frame with a store in the other form:**
`test_ragged_sequences.py::TestTheUniformBackend::test_a_store_given_as_a_sequence_of_cores` (2 calls), the test K5
wrote to pin today's behaviour; so F1 to F4 change that test alone.

### 2.5 The mutants the brief names (`mutate.py`, `mutants.sh`; record `records/mutants.tsv`)

Each mutant removes one input's entry selection in the engine (the name skipped in the loop at `:2261-2265`), or the
held variables' (`:2266-2267`), or the exit selection (`:2288-2289`), or the oracle's selection of `y`
(`backend/fitting.py:488`), or `ut3_unscale_coordinates`' of the scales; it runs nine test files that exercise the
uniform surface (`test_frontend_sampling`, `test_sampling_typed`, `test_transposes_typed`, `test_least_squares_oracle`,
`test_oracle_data_space`, `backend/test_uniform_fitting`, `test_packed_frontend`, `test_data_preparation`,
`test_engine_data_space`) **with every dedicated junk test deselected** (`-k 'not garbage and not junk and not dirty
and not hostile and not corrupt and not KpAtTTSlack and not Cast ...'`), three times: no default, layer 2, layer 1.

Failing reports (tests and subtests) beyond the unmutated tree's in the same mode (record `records/mutants.tsv`;
the unmutated tree: 172 passed in every mode, but 40 reports under layer 1, the canonical-output nodes of §2.2 in
these files):

| mutant (the selection removed) | no default | layer 2 (door) | layer 1 (made) |
|---|---|---|---|
| `y` | 3 | **47** | 43 |
| `w` (the sample) | 0 | **268** | 89 |
| `full_weight` | 2 | **30** | 30 |
| `D` (a store) | 0 | **326** | 5 |
| `L` (a store) | 0 | **329** | 99 |
| `V` (a direction) | 0 | **41** | 0 |
| `D_dot` (a raw direction) | 0 | **101** | 0 |
| the held variables | 0 | **52** | 2 |
| the exit selection | 0 | 0 | 0 |
| the oracle's selection of `y` | 3 | **28** | 28 |
| `ut3_unscale_coordinates`' of the scales | 0 | **20** | 6 |

Without the default, the few kills come from two tests that happen to put junk in (`test_least_squares_oracle.py::
TestQuery::test_the_uniform_layout_after_pack_batch`, `test_engine_data_space.py::TestTheUniformEdgeOfOne::
test_a_weight_whose_padding_would_overflow_when_squared`), none for the stores, the directions, the sample, the held
variables or the scales. **Layer 2 kills every input's mutant in ordinary tests**; layer 1 kills the data's and, with
finite junk in the cores (their contract), barely the stores' and not the directions' (D2: why layer 2's junk is
hostile in the cores). The exit selection is redundant wherever every input is selected and the frame's masks are
not a strict subset of the point's (the layered masks make every padded output a sum of products with a zero
factor): it matters only at TT slack, where `TestKpAtTTSlack` kills it (decision 153); the meta-test's `Env` adds one
TT-slack frame so that a second, ordinary-looking test kills it too (§5.3 M3).

### 2.6 What the default costs (`times.tsv` of each run; an `off` run of eight heavy files; `door_cost.py`)

Wall time on this machine is dominated by the other sessions' load (the reviewer's runs and the documentation
session's builds were running): the same file differs by up to 40% between runs, whatever the mode (record
`records/timing_off_build_door.txt`: eight heavy files, `off`, layer 1, layer 2). The two whole passes (67 files,
single process) took 2,504 s (layer 1) and 2,505 s (layer 2). The cost is measured where it arises instead
(`door_cost.py`, record `records/door_cost_126b2b90.txt`): the door's adaptation of one engine call (`probe`, `f`,
`g`, `JtJp` on a manifold frame) is **7.9%** of the call at `d = 4`, `W = 50` and **2.8%** at `d = 5`, `W = 200` (it is
one `where` per input, the engine's own entry selection again); layer 1 writes junk once per object a test makes. The
suite's time at `-n 2` is expected to move by a few percent at most; the build measures it (part T's gate, against
K6's 40 minutes).

### 2.7 `UniformCase`'s default flipped to `'hostile'`

On a scratch copy with `UniformCase(..., junk='hostile')` as the default, no plugin (record
`records/uniformcase_hostile.txt`): `test_sampling_uniform.py` and `test_contractions_sharding.py` (its user outside the
file; `test_dispatch.py`'s two users are jit and eager-jax rows the build runs): **the same 5 control nodes fail**
(rows 31 to 35), every other node passes, the covering design included. So the controls take `junk='finite'`
explicitly (K5's F8) and opt out of the door; `test_the_covering_design` names `junk='finite'` so that the finite
run stays beside the hostile one.

### 2.8 The carried items on today's tree (`carried_today.py`, `bond_widths.py`; record `records/carried_today_126b2b90.txt`)

- **A store given as a sequence** (decisions 154 to 156): on a uniform frame `U` as a list of padded slices **runs**,
  bitwise the supercore's call; `L` as a list of ragged cores raises numpy's `ValueError` "inhomogeneous shape"; on a
  uniform point `G` likewise (padded slices run; ragged cores, numpy's error). On a ragged frame `U` given as one padded
  supercore **runs** for `'z'` (which reads `D` and `L` only); on a ragged point `G` as a supercore, numpy's `einsum`
  error. `frame_form` reads `frame[0]` only (`:1867`).
- **An entries index at `W = (0,)`**: works on every path tried: the ragged and the uniform engine (`z` of shape
  `(0,)`, `f` `()`, the blocks of `g` exactly zero), `x.entries`, `ux.entries`, `pack_index` / `unpack_index`,
  `check_index`; probe at `W = (0,)` likewise (`(0, N_i)` per mode; packed `(3, 0, 5)`).
- **The uniform one-hot `'w'`**: in the result dtype (`float32` on a `float32` point, `float64` on `float64`; with a
  `float64` `y` on a `float32` point, `float32`), as the ragged engine's members.
- **0/1 float masks**: the engine runs on them, bitwise the boolean masks' call (`_masked` casts to `bool`);
  `UniformTuckerTensorTrain` refuses them (`must be a boolean array`), so only a backend user reaches the engine with
  them.
- **E7**: a probe kind's held `f` given as a `PackedVectors` is told "an apply or entries c has no mode axis".
- **E8 / E9**: on a point padded wider (`N=7, n=4, r=4`) the named fix (`t3_to_ut3` at its default widths) meets E12
  (`D_dot has shape (3, 3, 5), where ... the stores give the core axes (4, 7)`); with the frame's widths named, the
  direction's call equals the ragged call per element.
- **Unequal padded bond widths** (decision 153): `ufv_conversions.t3frame_to_ut3frame(frame, rL=3, rR=5)` (and the
  variations at the same widths): every name of the probe kind's manifold call equals the ragged call; with the
  reader's two widths swapped (`_read_setting`, `:1150-1151`) the call raises E12 on `H`. No test today has
  `rL != rR` padded widths (`UniformCase`'s pads are `max(rL) = max(rR) = 3`).
- **The frontend rescalings' sample members** (decision 168): `None` and a string get `ValueError: ... sample (mode 1)
  has shape ()`; a list member **runs**; the same sample given to `x.probe` or `packing.check_vectors` is a
  `TypeError` (`vectors[1] must be one array (numpy or jax) of shape W+(Ni,); got a NoneType`, `a str`, `a list`); a
  number is a `ValueError` everywhere. `packing._is_member` (`packing.py:172-178`) is the layer's rule.

### 2.9 Against the plan

(a) **"The test helpers that build uniform objects and packed data"**: there are four, and they cover the harness's
fits and `test_sampling_uniform.py`; most tests call the library's constructors directly (§2.1). Putting junk in the
helpers alone would leave `test_fitting.py`, `test_packed_frontend.py`, `test_oracle_sweep.py` and every other test
that builds its point with `from_t3` on zeros, and G-1 would not have been found. The design acts where the tests call
the constructors (O1).
(b) **The surface list** ("`ut3_sampling.__all__`, `utv_sampling.__all__`, the engine, the uniform oracle route,
`ut3_unscale_coordinates`"): 22 names. It misses the frontend's uniform methods (`UniformTuckerTensorTrain`'s 14
sampling methods, `UT3Tangent`'s 6), `PackedVectors`, the frontend batch's `pack`, `take`, `data_metric`, both local
models, the optimizers and the uniform geometries (G-1 and G-2 are both outside the list). The meta-test enumerates
those too, with the rest of the uniform library's public names in an explicit backlog bucket (§3.2).
(c) **"The outputs bitwise equal"**: on clean and junk inputs written into copies of the same layout (K5's rule) every
case of the prototype is bitwise equal, signed zeros aside (`array_equal` treats `-0.0 == 0.0`); the meta-test asserts
`array_equal`, and finiteness.
(d) **"Small"**: the fixtures and the meta-test are; the carried items add four refusal rows, three word changes and
four tests, and the measurements found three library points (G-1, G-2, G-3) that the plan could not foresee.
(e) **P19's list** has "`testing_strategy.md` (hostile fixtures, the meta-test)": K7 writes those sections (prose
§2), so that line is K7's; P19 keeps the page's other stale lines, if any.

---

## 3. The design

### 3.1 The hostile default (`tests/_hostile_padding.py`)

**Where to put the junk, from the contract.** G2 has two halves: a function that holds the masks neutralizes junk in
any input ("liberal in"), and every output's padding is zero ("canonical out"). Erosion happens where code that does
*not* hold the masks starts to rely on zeros it was always given, and where a mask-holder stops selecting one input
because no test gave that input junk. A test sees the first only if the data it makes have junk; it sees the second
only if every input of every mask-holder call has junk, including the calls the library makes internally (an
optimizer's, a local model's), which no test controls. Hence two layers, and no third: outputs are never touched
(that would contradict the canonical-out guarantee the library's own callers may rely on; the investigation rejected
it, §10.9).

**Layer 1, what a test makes.** The constructors are wrapped (in the test process only) so that a call whose caller
is a file of `tests/` (the test or a helper) returns its result with junk in the padding; a call from the library
returns it unchanged. The constructors (from §2.1): `UniformTuckerTensorTrain.from_t3`, `randn`, `zeros`, `ones`;
`ut3_conversions.t3_to_ut3`; `UT3Frame.from_t3frame`; `ufv_conversions.t3frame_to_ut3frame`; `UT3Tangent.from_t3tangent`,
`zeros`, `unit`; `UniformManifoldGeometry.randn`, `UniformCorewiseGeometry.randn`; `PackedVectors.pack`;
`packing.pack_vectors`; `uniform_fitting.pack_batch`; the frontend `LeastSquaresBatch.pack`. (`pack_index` has no
padding.) The cores of a point, a frame or a tangent get **finite** junk: the user's contract is that the padding of
cores is finite (the rest of the uniform library masks by a product); packed data get **hostile** junk (`+inf`,
`-inf`, `nan` in different slots), which the contract allows anywhere.

**Layer 2, the door.** The engine, `LeastSquaresOracle.query` and `ut3_unscale_coordinates` are wrapped so that, on a
uniform frame or point, every input they read gets hostile junk in its padding (a copy): the stores (or the point's
supercores), the directions, `Vc`, the sample's edge, a probe `y` and full weight, a probe held `z`, `r`, `w_tilde`,
`Jp`; the oracle's batch members; the unscaling's supercores and scales. Hostile in the cores too: inside the sampling
layer every input is selected (the plan's §1.3, "inside sampling an input's padding may hold anything"), and with
finite junk the layered masks hide a missing selection of a store (K0's lesson in `K_IMPLEMENTER_CARRYOVER.md`). A
held site or bond variable (`mu`, `nu`, `xi`, `eta`) is not junked by the door (`TestHeld` isolates it). Whatever the
wrapper cannot read (a malformed call, a ragged frame) it passes on unchanged, so every refusal is the library's.

**What "the padding" is.** Read off each object's own masks and shape by the plugin's own table (a point's `B` on
`down` and `N`, `G` on `left`, `down`, `left`; a frame's four stores; `V` and `H`; the edge of a packed array by its
mode sizes), never `sampling_variables._UNIFORM_MASKS`: a shared table would leave unjunked the very slot a broken
entry of the engine's table stops selecting, and the mutant of the brief would survive. The masks themselves are
trusted here: a too-permissive mask is the other bug class, caught by exact-mask assertions, not by junk
(`testing_strategy.md`, "The two tools").

**Garbage, by dtype.** Floating and complex arrays only (integer arrays, an index, and boolean masks never). Finite:
`1e3` times a standard normal draw (complex: the same in both parts). Hostile: `+inf`, `-inf` or `nan` by the size and
sign of a normal draw (`> 0.5`, `< -0.5`, else), so one call has all three (K5's `junk_like`, ruled for its O3). Cast to
the array's dtype (a float32 array gets float32 `inf`); written with the array's module (`jnp.where` for a jax array).
A tracer is passed through untouched (a constructor inside `jit` is the library's program; the program-size gate
counts instructions and must see the library's).

**Seeded per test.** A generator seeded by `(crc32(node id), a counter reset at each test's setup)`: a failing test
reproduces alone, in any order, under xdist, and the junk does not depend on which tests ran before.

**Opting out** (`canonical_padding`, a `contextlib.ContextDecorator`: a decorator of a test method, or a `with`
block). Its reason starts with one of three categories, else a `ValueError` at import: `canonical output` (the test
asserts zeros a constructor returns), `precondition` (its subject is a raw function that holds no masks, under its
stated precondition), `negative control` (it removes a mask on purpose; hostile junk would fail its check on the junk
itself). A test that compares two objects' padding, or builds its reference from the uniform object, is **rewritten**
to read the real slots, not opted out (§2.2's rows 25, 26, 28 to 30). The categories are the testing note's (prose
§2.2); a reviewer reads each opt-out's reason.

**Switches.** `T3TOOLBOX_HOSTILE_PADDING=off` (a whole session without the default) and `=finite` (finite junk
everywhere): for telling, when a test fails, whether the junk is the cause. CI runs the default.

**Why a plugin and not helpers (O1).** A helper protects the tests that call it; the constructors are what the tests
call (§2.1), and what a new test will call. Converting the ~750 sites to helpers is a large diff whose protection
erodes with the next test written with `from_t3`. A plugin acts on every test, including the ones not yet written,
and the door acts on the library's own internal calls, which no helper reaches. The cost is that a test does not
read what it gets: the conftest docstring, the testing note and a reason on every opt-out say it, and a failure
under the default is told apart by the switch. The precedent: `conftest.py` already patches `unittest.TestCase.subTest`
for every test (the builtin-labels guard).

### 3.2 The coverage meta-test (`tests/test_junk_coverage.py`)

**The enumeration.** `SOURCES`: the `__all__` of `ut3_sampling`, `utv_sampling`, `sampling_variables`,
`data_preparation`, `packing`, `uniform_fitting`, `jets`, `t3toolbox.optimizers`; the public methods and properties
(dataclass fields excluded) of `UniformTuckerTensorTrain`, `PackedVectors`, `UT3Tangent`, `UniformManifoldGeometry`,
`UniformCorewiseGeometry`, the frontend `LeastSquaresBatch` and `LocalModel`, the backend `LeastSquaresBatch`,
`LeastSquaresOracle`, `UniformManifoldGeometryOps`, `UniformCorewiseGeometryOps` and the backend `LocalModel`; the
four backend optimizers by name. 316 names today (`surface.py`). Each name is in exactly one of seven buckets; the
test fails on a name in none (a new public function), on a bucket entry no longer public (a removed one), and on a
name in two.

**The buckets.**

| bucket | meaning | what the test checks | today's names |
|---|---|---|---|
| `CASES` | takes a uniform object or packed data and is in G2's scope | a junk case (below) | the 19 twins, the engine, the oracle's `query`, `ut3_unscale_coordinates`, `unpack_vectors`, `unpack_index`; the frontend's 14 + 6 sampling methods and `unscale_coordinates`; `PackedVectors.unpack`, `allclose`; the frontend batch's `take`, `data_metric`, `unpack`; the frontend and backend `LocalModel`s' methods on a uniform point; the four optimizers (manifold rows; corewise rows per O3) |
| `PRECONDITION` | a raw function that holds no masks | its docstring says "It holds no masks" and "zero padding" (whitespace-normalized); a case on zero padding gives zero padding out | `jets.probe_data_metric`, `jets.affine_jet`, the backend `LeastSquaresBatch.data_metric` |
| `CANONICAL` | builds uniform data from the ragged form | a case: its output's padding is zero | `pack_vectors`, `pack_index`, `pack_batch`, `uniform_minimal`, `PackedVectors.pack`, the frontend batch's `pack`, `UniformTuckerTensorTrain.from_t3`, `zeros`, `ones`, `randn` |
| `RAGGED` | the ragged layer: refuses a packed array | none (the K3 to K6 refusal tests own the refusal) | the checkers of `packing`, the ragged helpers of `jets` and `data_preparation`, `t3_unscale_coordinates`, the backend batch's `check`, `take`, `n_measurements` (they read the packed batch structurally only: `take` is a case on the frontend) |
| `STRUCTURE` | reads no array's values | none | `HeldVariables`, `frame_form`, `frame_shape`, `frame_stack_shape`, `frame_padded_width`, `computed_names`, `form_of`; properties (`d`, `N`, `shape`, `stack_shape`, ...), `validate`, `copy`, `to_jax`, `to_numpy`, `contains_jax`, `save`, `load` |
| `KNOWN` | a case that does not hold today, with its reason and the slice that owns it (O3 as recommended: the optimizers' and `LocalModel.retract`'s corewise rows, "the additive retraction carries the start's padding: the backlog's audit of the uniform retractions") | the case runs, its real slots must be equal and finite, and its padding must still hold junk: when the owner fixes it the test fails and says to move the entry to `CASES` | the corewise optimizer rows |
| `BACKLOG` | the rest of the uniform library: G2 is not yet its contract (the plan's §10, "a possible Part 3") | none; its size is printed | the orthogonalizations, `t3svd`, `rank_adjustment_sweep`, `+`/`*`-type and stacking methods, the weights, the geometries' `project`, `retract`, `transport`, `inner`, `norm`, ... (about 150 names) |

**A junk case.** A function of an `Env` (the inputs) returning the outputs, and the reader of the outputs' padding.
`Env(seed, junk)` draws ragged objects from the seed (a point, a direction, an orthogonal frame and a tangent at it,
input jets, an index, a probe `c`, an apply `c`, `y`, scales), converts them at widths wider than tight (`N=7, n=4,
r=4`: every core has padding) and, with `junk`, writes junk into every padded slot (finite in cores, hostile in data)
in a copy of each array's own layout (K5's rule for a bitwise comparison). It also builds one frame at TT slack (its
masks a strict subset of its point's: `TestKpAtTTSlack`'s construction), on which the twins' Hessians run as a second
case each, so that a missing exit selection fails here too (§2.5). The case is called on `Env(s, None)` and
on `Env(s, 'hostile')` (the same real slots), with warnings silenced; then: the same number of output leaves; each
leaf the same shape and dtype and `np.array_equal` (equal values; a signed zero equals zero); each finite; and the
padding of each output exactly zero, read by its type:

| output | its padding |
|---|---|
| a packed array `(d,)+...+(N,)` (a probe result) | the edge beyond each mode's size, by the point's or frame's shape |
| a supercore pair (a corewise transpose or Hessian; `ut3_unscale_coordinates`) | the point's masks (`B`: `down`, `N`; `G`: `left`, `down`, `left`), right-aligned past `[W]+[K]` |
| a `UT3Variations` `.data` (a `utv_` transpose), a `UT3Tangent` | its own variation masks (one per core) |
| a `PackedVectors` | its own `mode_sizes`, and the `mode_sizes` equal |
| a `UniformTuckerTensorTrain` (an optimizer's result, `LocalModel.retract`) | its own masks |
| a number, an apply or entries array, a `HeldVariables`' leaves | none (only equal and finite) |

**The precondition form.** `PRECONDITION[name] = (the function, a case on zero-padded inputs)`; the test checks the
docstring's two phrases and that the case's output has zero padding ("canonical in, canonical out": the
investigation's second half). G-3's two sentences make the check pass.

**How a missing registration is tested.** `TestTheRegistry.test_a_new_public_function_is_caught`: with
`unittest.mock.patch.object(ut3_sampling, '__all__', ut3_sampling.__all__ + ['ut3_new_function'])`, the enumeration
reports exactly `{'ut3_sampling.ut3_new_function'}`; and for a class, a method added with `patch.object(PackedVectors,
'new_method', lambda self: None, create=True)` is reported. A reviewer's mutant does the same for real in a scratch copy
(adds a public function to `ut3_sampling.py` and to its `__all__`): the suite fails on that test.

**Cost.** The prototype's 50 cases and the registry run in 2 s (record `records/proto_meta_test_126b2b90.txt`); the
full registry (about 70 cases, every optimizer at three iterations on both geometries) is estimated at under 10 s.

### 3.3 The library changes

- **G-1** (fixed in K7, D7): `_require_at_frame` masks the uniform frames before the numerical compare (prose §1.4).
  It refuses nothing that runs today; it stops a false refusal.
- **G-3** (D8): the two precondition sentences (prose §1.5).
- **F1 to F4** (O2): `frame_form` reads each store's container (prose §0, §1.1).
- **E7, E8, E9**: words (prose §0, §1.2, §1.3).
- **F5** (O4): `fitting._sample_widths` reads each member by `packing._is_member` (prose §0).
- **G-2** (O3): nothing unless ruled.

### 3.4 What earlier slices carried into K7, item by item

(a) **The stores' container** (K5, 154 to 156): built, in `frame_form` (the one reader of a frame's structure, called
by the engine, the twins, the oracle, the geometry, the dense reference), both layouts (no mixing, either way).
`test_a_store_given_as_a_sequence_of_cores` changes knowingly into four refusal rows. O2.
(b) **An entries index at `W = (0,)`** (K2, K3): works today (§2.8); a test pins it on both layers and the frontend
(the outputs' shapes, `f` zero, the blocks zero, the fix-free path), no library change.
(c) **The opt-out for `TestKpAtTTSlack`'s negative controls** (K5's F8): `@canonical_padding('negative control: ...')`
on the two control methods (and the apply/entries controls), which keep their explicit finite junk; the check method
itself runs under the default.
(d) **Unequal padded bond widths** (K5, 153): a test (`test_sampling_uniform.py`, `TestEquivalence`), one case per
kind on a frame padded `rL=3`, `rR=5` against ragged, every name; it kills the swap (`bond_widths.py`).
(e) **The uniform one-hot `'w'`'s dtype** (153): a test: on a `float32` point `'w'` is `float32`; on `float64`,
`float64`; with a `float64` `y` on a `float32` point, `float32` (the result dtype), as the ragged members.
(f) **0/1 float masks** (153): a test: the engine on a point whose masks are `float64` 0/1 gives bitwise the boolean
masks' outputs (a mutant dropping `dtype=bool` in `_masked` makes `&` raise on floats).
(g) **E8 and E9's fixes, E7's second ending** (157): built (words; prose §0); their rows in the refusal file assert the
whole message and run the fix on a point padded wider and a frame padded unequally.
(h) **`None`, a string or a list among a sample's members on the frontend rescalings** (168): O4; recommended: the
layer's `_is_member` (a `TypeError`, as `x.probe` and the checkers already give for the same sample).

---

## 4. The texts

All in `k7/prose_edits.md`: §0 the refusal rows (F1 to F5, E7, E8, E9), §1 the library texts in full, §2 the page
sections in full, §3 the test infrastructure's docstrings, §4 the annotations (none changed).

---

## 5. The tests

### 5.1 New tests, each with its oracle (never the library against itself)

1. **The plugin** (`tests/test_hostile_padding.py`, new, small): layer 1 gives junk to a test's `from_t3`,
   `PackedVectors.pack`, `pack_vectors` and `pack_batch` (the padding non-zero, `inf` and `nan` present in data,
   finite in cores; the real slots bitwise the library's), and none to the library's own call of `pack_vectors`
   (through `PackedVectors.pack`'s body); layer 2 hands the engine junk (a spy on `_masked`'s input, under `mock`);
   `canonical_padding` turns both off in a method and in a `with` block, and refuses a reason of no category;
   `T3TOOLBOX_HOSTILE_PADDING=off` is read (a subprocess, as `test_jax_absent` does); the same node id gives the same
   junk.
2. **The meta-test** (`tests/test_junk_coverage.py`): `TestTheRegistry` (every name classified once; no stale entry;
   a new module function and a new method each caught; the preconditions stated), `TestJunkCases` (each case,
   `subTest(name=...)`), `TestCanonicalCases`, `TestPreconditionCases`.
3. **The store refusals** (`test_ragged_sequences.py`, replacing `test_a_store_given_as_a_sequence_of_cores`): F1 to
   F4, each store alone (`U`, `L`, `R`; `G`) as a list and as a tuple, of padded slices and of ragged cores; the whole
   message; the fix run (`np.stack`; the whole conversion; `tuple(U)`), against the supercore's call (bitwise) or the
   ragged call (per element). Through the engine, one twin of each module and the oracle (the reader is shared:
   §2.8's trace).
4. **E7, E8, E9** (`test_ragged_sequences.py`): E7 for a probe `f` and an apply `z` held as a `PackedVectors`; E8 and
   E9 on a point padded wider and a frame padded unequally, the whole message with the widths, the named conversion
   run to its end against the ragged call.
5. **F5** (`test_data_preparation.py` or the frontend's file): `None`, a string, a list, a tuple, a dict as a member,
   each alone, both faces; the whole message; the fix (`np.asarray`) against the backend's result. A number keeps F3.
6. **G-1** (`test_fitting.py`): a trial tangent whose frame is the model's frame with junk written into its padding
   (a copy) is accepted, and `gradient`, `hessian` give the values of the same tangent at the model's own frame
   object; a frame different on a real slot is still refused. (The nine nodes of §2.2 also pass again.)
7. **`W = (0,)`** (`test_sampling_uniform.py`, `TestTheIndex`): the ragged and uniform engines and both frontends at
   an empty index: shapes `(0,) + C`, `f == 0`, the blocks of `g` exactly zero; and probe at `W = (0,)`.
8. **Bond widths, `'w'`'s dtype, float masks** (`test_sampling_uniform.py`): §3.4 (d), (e), (f).
9. **Every refusal row with its fix run to its end** (items 3 to 5).

### 5.2 The tests that change, and how

The 17 nodes of §2.2 that are not G-1 (rows 14 to 30), each as its row says: 12 opt-outs (10 `canonical output`,
one of them around one line; 2 `precondition`, around the packed lines) and 5 rewrites to the real slots; the 5
control nodes of rows 31 to 35 (opt-out, `negative control`, and `junk='finite'` named); `UniformCase`'s default junk
becomes `'hostile'` and `TestEquivalence.test_the_covering_design` names `junk='finite'` (so the finite run stays);
`test_a_store_given_as_a_sequence_of_cores` replaced (5.1 item 3). Nothing else changes: the 13 G-1 nodes pass on
part L's library unchanged.

### 5.3 Mutations (in a scratch copy, `python -B`), each with the test that must kill it

| # | mutant | killed by |
|---|---|---|
| M1 | one input's entry selection removed in the engine (each of `y`, `w`, `full_weight`, `D`, `U`, `L`, `R`, `V`, `H`, `D_dot`, `L_dot`, `Vc`) | **a default test**, the dedicated junk tests deselected (§2.5): 30 to 329 reports under layer 2 for each input tried |
| M2 | the held variables' entry selection removed | the default: 52 reports under layer 2 |
| M3 | the exit selection removed | `TestKpAtTTSlack` (today), and the meta-test's TT-slack case (the default does not: §2.5) |
| M4 | the oracle's selection of `y` removed | the default (any uniform probe fit asking `y_block_sumsq` or `f_resolution`) |
| M5 | `ut3_unscale_coordinates`' selection of the scales removed | the default (`unscale_coordinates` on a test's `PackedVectors`) |
| M6 | a public function added to `ut3_sampling` (and its `__all__`) with no case | `TestTheRegistry.test_every_name_is_classified_once` |
| M7 | a public method added to `PackedVectors` with no case | the same |
| M8 | the plugin's table reads the engine's `_UNIFORM_MASKS` (the shared-table mistake) | M1 survives for the mutated entry: the plugin's own test (5.1 item 1) asserts its table is its own (no import of the engine's private names) |
| M9 | layer 1 junks the library's own calls too | `test_hostile_padding.py`'s library-call row; and the suite (the canonical-out guarantees the library relies on) |
| M10 | `canonical_padding` accepts any reason | its refusal row |
| M11 | `_require_at_frame` without the masking (G-1 back) | 5.1 item 6 and the nine `test_fitting.py` nodes |
| M12 | `frame_form` without one layout's store check | its rows (item 3) |
| M13 | E8/E9 without the widths | item 4 (the fix run on the wider point) |
| M14 | the reader's two TT widths swapped | item 8 (bond widths) |
| M15 | `_masked` without `dtype=bool` | item 8 (float masks) |
| M16 | `_sample_widths` without `_is_member` | item 5 |
| M17 | the meta-test's padding check on the edge only (not the masks) | the corewise transposes' case with junk in the rank padding |

---

## 6. Pages

`docs/contributor/testing_strategy.md` (prose §2): the precision on what garbage may be (stale since K5: the sampling
layer selects), the two new sections, checklist item 3. No other page changes; no example changes; no module doctest
changes (the words of E7 to E9 and F1 to F5 appear in no doctest: a scan of `>>>` blocks for the old endings, `k7`
record).

---

## 7. The order of the work, the parts, the evidence

### 7.1 Parts (K5's and K6's pattern: step scripts in `k7/steps/`, each part reproducible from the commit before it by `remake.sh`)

- **Part L, the library** (additive or word changes only, on the unchanged tests): G-1, G-3, E7, E8, E9; F1 to F4 and
  F5 per the rulings; G-2 per O3. Then the tests that pin the changed behaviour (`test_a_store_...`, the K5 rows of
  E7 to E9, the rescalings' rows) are converted in the same part, since their subject changes. Gate: the suite
  green, its tally against K6's log (every difference a row of this note), the module doctests, the refusal rows.
- **Part T, the tests under the default** (on part L's library): the plugin and `conftest.py`, the opt-outs and
  rewrites of §5.2, `UniformCase`'s default, the carried tests of §5.1 (items 6 to 8). Gate: the suite green with the
  default on, and again with `T3TOOLBOX_HOSTILE_PADDING=off` (the same nodes pass: nothing depends on the junk);
  `test_dispatch.py` included (the build's first run of it under the default; its jit rows pass tracers through);
  the tally by label against part L (the only differences: new nodes, and labels of rewritten tests).
- **Part M, the meta-test** (on part T): `test_junk_coverage.py`, the testing note's sections. Gate: the full gate
  (the suite, module doctests, the pages on a copy made from the commit, the examples, Sphinx `-W` on that copy, the
  slow tier on its three files); the mutants of §5.3; the floor environment on the changed files.

### 7.2 Expected state

The surface diff of the library: no public name added or removed; four new refusal rows (F1 to F4, O2) and one (F5,
O4) if ruled; three message endings changed (E7, E8, E9); G-1's false refusal gone; two docstring sentences. The
suite: about 2,047 + 25 nodes (the meta-test's classes, the plugin's tests, the carried tests), time within a few
percent of K6's. For
P19: nothing of the testing note (done here); the upgrade note's line for F1 to F4 and F5 if ruled (a backend user's
mixed frame and a list member are refused; neither was released in this form: `frame_form` is new on the branch).

---

## 8. Decisions (mine; each with its reason)

- **D1. Two layers, never the outputs.** Layer 1 checks the code between a user's data and the mask-holders; layer 2
  checks the mask-holders on every call the suite makes, the library's internal calls included. Junk in outputs is
  the rejected test mode (§10.9).
- **D2. Finite junk in cores in layer 1, hostile in layer 2.** The user's contract (cores finite) bounds what a test
  may hand the library's non-sampling code; inside the sampling layer every input is selected, and only non-finite
  junk exposes a single missing selection (finite junk in a store is hidden by the layered masks).
- **D3. The plugin's own table of the padding**, never the engine's (the brief's mutant would survive a shared table).
- **D4. The padding read off masks, the real region trusted** (exact-mask tests own the masks).
- **D5. Seeded by node id**, reset per test.
- **D6. Three opt-out categories**, validated; a test that compares padding or builds its reference from the uniform
  object is rewritten, not opted out.
- **D7. G-1 fixed in K7.** The function's own stated contract and its two siblings; one line; it refuses nothing that
  runs. Found only by the hostile default: the guard's purpose exactly.
- **D8. G-3's two sentences**, so the precondition bucket's check is true of the code.
- **D9. `frame_form`'s two existing `ValueError`s for a non-tuple frame and a wrong count kept** (a frame is not a
  per-mode object; its count is a count). Noted for the exception audit, not changed here.
- **D10. K5's junk matrix stays a review tool**, not a permanent test: the door covers every input of every call; the
  per-axis isolation is what a reviewer runs when a selection changes.
- **D11. `UniformCase`'s default `'hostile'`**, the covering design's finite run kept by naming it.
- **D12. `W = (0,)`, the `'w'` dtype, float masks, bond widths: tests only**, no library change (each works today).
- **D13. The meta-test's backlog bucket is explicit** (every name listed), so a new method on a uniform class is
  classified in review, in or out of G2's scope.

---

## 9. Open points (each with a recommendation; **M** marks the maintainer's)

- **O1 (M?). The mechanism of the hostile default.** The plan says "the test helpers"; the tests use the library's
  constructors (§2.1). Recommended: the conftest plugin of §3.1 (both layers), with the reasons of §3.1 "Why a
  plugin". Alternatives: (a) the helpers only (a third of the suite; G-1 not found); (b) explicit helpers and ~750
  call sites converted (large; erodes with the next test). A change of how every test runs: the orchestrator may
  want the maintainer's word.
- **O2. The stores' container refused** (F1 to F4): a new refusal of two things that run today (a list of padded
  slices on a uniform frame; an array of equal cores on a ragged one), neither released (`frame_form` and the uniform
  engine are the branch's). Recommended: refuse both layouts in `frame_form` (no mixing; one reader), as tabled.
- **O3. G-2, the corewise retraction carries the start's junk.** Recommended: **hand on to the backlog's audit of the
  uniform retractions** (the plan's §10 names them; no number is wrong; the real slots are bitwise), and the meta-test
  registers the optimizers' and `LocalModel.retract`'s corewise rows in a `KNOWN` bucket with this reason, the
  manifold rows as cases; the alternative, one selection of the result in `UniformCorewiseGeometryOps.retract` (and
  `utv_corewise_retract` for the frontend geometry), is small but is the backlog's function.
- **O4. F5, a sample member by the layer's rule** on the frontend rescalings: recommended (the same sample is refused
  by `x.probe` and the checkers today; a list member running only here is the inconsistency decision 168 noticed). A
  new refusal of a list member, which runs today.
