# K5 part T: handover (the part T implementer: the conversion, the tree, the evidence)

2026-12-03, on `k5-wip` (K5's design signed off and approved, decision 143). Part T is in the working tree,
uncommitted: **22 files under `tests/` (190 lines added, 101 removed); nothing under `t3toolbox/`, `docs/` or
`examples/`.** The conversion: `k5/steps/stepT_*.py` (20 steps, with `_edit.py`); the file table and its per-file runs:
`k5/partT_progress.md`; the nodes left: `k5/partT_LEFT_FOR_PARTS_S_AND_R.txt`. Scratch: `scratchpad/k5_partT/`.

**How part T is made, and how to make it again.** From `HEAD` (whose `t3toolbox/` and `tests/` equal K4's `614676f9`:
`git diff 614676f9 HEAD --stat -- t3toolbox tests` is empty):

    cd dev/graded_messages/implementation/k5/steps
    TREE=<dir> ./remake.sh T_derivative_data T_sampling_uniform T_engine_data_space T_sampling_functions \
        T_sampling_typed T_transposes_typed T_uniform_probing T_dispatch T_least_squares_oracle T_oracle_data_space \
        T_fits T_fitting T_padded_start T_uniform_curvature T_curvature T_uniform_fitting T_data_preparation \
        T_jax_absent T_imports T_kp_slack

On the working tree the same steps ran in that order with the repository's root; then `diff -r` of the working tree's
`tests/` and `t3toolbox/` against the copy the suite ran on (§3.1): **identical, both**. `remake.sh` now takes its tree
from `TREE=` only (no default: parts S and R share the script); their lines are unchanged. **Parts S and R apply after
part T:** `TREE=<dir> ./remake.sh <the 20 T steps> S1 S2 S3_tests` and `... S1 S2 S3_tests R1 R2 R3 R4 R5_tests` run
with every replacement found (their exact-match assertions would fail on a line part T touched).

## 1. What part T changed

The design's record run (`k5/red_protoT.txt`, the prototype with the designer's shim) has 48 red nodes. **The design's
count, corrected:** its prose says 33 for part T and 15 for part R, but its own table counts 36 and 12. Part T converts
27, converts 5 in part, and leaves 4 unconverted on purpose; **21 nodes are left** (§2).

| class (the red list) | nodes | converted in T | left |
|---|---|---|---|
| a ragged sample, `y`, held `c` to the uniform engine or a twin (ENG) | 25 | 16 (`test_engine_data_space` 3, `test_sampling_typed` 2, `test_transposes_typed` 2, `test_uniform_probing` 2, `test_dispatch` 4, `test_least_squares_oracle` 1, `backend/test_padded_start` 1, `backend/test_uniform_curvature` 1); 5 in part (`test_engine_data_space::TestTheUniformEdgeOfOne` 4, `test_sampling_functions::test_a_core_axis_of_size_one_raises`) | 9: the 5 in part; `TestTheUniformTwins` x2 (not converted); the design's R 2 |
| a name K5 deletes, used as a tool or as the subject (NAME) | 6 | 4 (`backend/test_uniform_fitting` 3, `backend/test_curvature` 1) | 2 (the design's R) |
| `pack_batch` given a packed batch (PB) | 5 | 3 (`test_fitting` 2, `backend/test_optimizers` 1, both through a harness) | 2 (not converted: their subject is the keeping) |
| ragged scales to `ut3_unscale_coordinates` (SC) | 3 | 3 (`test_data_preparation` 2, `test_dispatch` 1) | 0 |
| `test_jax_absent`'s script | 1 | 1 | 0 |
| behaviour, words, exception types K5 changes (the design's R) | 8 | 0 | 8 |
| **total** | **48** | **27, and 5 in part** | **21** |

**Beyond the red list** (the designer's shim class: the tests' uses of the deleted names as tools, not red in the record
run because the shim repointed them): the harness `tests/_derivative_data.py` (`is_packed` → `packing.form_of(...) ==
'packed'`; every derivative fit of a probe kind reaches it), `test_sampling_uniform`'s `UniformCase` (2 sites, every
uniform node of the file) and its two R nodes' own tools, `test_least_squares_oracle` (`is_packed`),
`test_oracle_data_space`'s import, `backend/test_uniform_curvature`'s dirty call, `test_data_metric` (3 imports),
`test_jets` (2), `test_optimizers_frontend` (1), `test_frontend_sampling` (1). After part T no test names
`pack_if_ragged`, `is_packed`, `pack_sample` or `ut3_operations.pack_vectors` / `unpack_vectors` but the R subjects
(`test_packing`'s re-export identities, `test_sampling_uniform`'s `pack_if_ragged` line, `test_uniform_fitting`'s
`pack_sample` rows): checked by `grep` on the tree.

**Where:** at the call when the same object also serves the ragged layer or a dense reference (a packer per layout, or
a packed twin of the object beside the ragged one); where the object is made when every user is the uniform backend
(`test_a_packed_object_has_the_edge_N`, the jvp test of `test_dispatch`). Every pack is at the object's own `N`
(`frame[0].shape[-1]`, `uframe[0].shape[-1]`, `ux.N`, `xu.N`, `uframe.N`, or the test's own `N` / `max(SHAPE)` where
the frame is built with it); a wrong width would be the engine's refusal of the packed sample's `N`, not a silent pass.
A probe result compared with ragged is read back with `packing.unpack_vectors(z, SHAPE)` (`test_sampling_typed`:
`SHAPE` the point's mode sizes) or sliced on its real modes as before (`test_padded_start`). In `test_dispatch` every
pack is outside the trace (a packed jax array as the jit's argument or a closed-over constant: K3's lesson).

**Two harnesses** pass through what they need not convert: `_fits.uniform` and `test_fitting._backend_model` pack a
batch only when its sample is ragged (an entries index given as one array is the packed form already: `_fits.
frontend_batch`'s rule since K4). On today's library this is the same batch (`pack_batch` keeps a packed sample; an
entries batch has nothing else to pack).

**New: `TestKpAtTTSlack` for apply and entries** (the design's §5.1 item 6, decision 11). `TestKpAtTTSlack` (probe; its
three nodes and their bodies unchanged in what they run) reads `KIND, ORDER, F_IN` from class attributes;
`TestKpAtTTSlackApply` (apply at `(2,)`: the check and both controls, 3 nodes) and `TestKpAtTTSlackEntries` (entries at
`()`: the check and the first control, 2 nodes) subclass it. **Entries has no second control:** the entries index has
no edge, so the engine holds no sample mask on `N` to remove; with the `'w'` entry mask and the exit mask removed the
check still passes (measured by `k5/kp_slack.py` on part T's copy, as the designer measured it on today's tree and the
prototype). The inherited test is set to `None` in the subclass (neither unittest nor pytest collects a non-callable),
and the class docstring says why. All five pass on today's library and on the prototype library.

## 2. What is left to parts S and R, by node

`k5/partT_LEFT_FOR_PARTS_S_AND_R.txt` (node | class | reason | part | what the part does): **21 nodes**, all part R's
(part S's builder converts its own: below).

- **5 converted in part** (their call forms converted; rows whose subject K5 changes stay red under R). The design's
  run could not see them: the sample's refusal (E1) fired first. `test_engine_data_space::TestTheUniformEdgeOfOne`'s
  `test_y_and_the_weight_constant_over_the_edge`, `test_mixed_edges`, `test_modes_with_different_size_1_axes`,
  `test_finite_junk_in_the_padding_of_y_and_the_full_weight` (rows that hand the uniform engine a ragged `y` or full
  weight: E3 / E4, a `TypeError`); `test_sampling_functions::test_a_core_axis_of_size_one_raises` (once the sample is
  packed it reaches its subject, and its uniform rows' regex meets E12's words).
- **4 not converted** (the design classed them T; their subject is the old form itself, so converting would make them
  duplicates or tests of nothing: the rule of the orchestrator's message and part T's reviewer's, and K4 part T's
  `test_the_uniform_classes` precedent): `test_sampling_functions::TestTheUniformTwins::test_the_point_twins` and
  `::test_the_tangent_twins` (their `'ragged'` rows: a ragged sample to each twin, probe asserted a `tuple`, the
  mirror K5 deletes; their `'packed'` rows are the converted form already),
  `test_oracle_data_space::TestPacking::test_pack_batch_packs_the_weight_by_the_rule_of_y` and
  `test_ragged_sequences::TestTheBatchReadsAnIndexInItsForm::test_ragged_and_packed` (their lines
  `pack_batch(packed)` with `assertIs` test that a packed batch is kept: B1 under K5). No subtest whose label names the
  ragged form on the uniform backend is converted (also left as they are: the `('uniform', list)` and `'ragged in'`
  rows above).
- **12, the design's part R** (two with their tools repointed in T): `test_sampling_uniform` 3, `test_oracle_data_space::
  test_the_engine_s_rule_when_the_engine_is_not_asked`, `backend/test_uniform_fitting::TestPackSampleAndData::
  test_the_forms`, `test_data_preparation::test_packed_scales_are_the_ragged_ones`, `test_frontend_sampling::
  test_a_malformed_sample_raises`, `test_packing`'s re-export identities, `test_import_graph`, `test_sampling_graph`,
  `test_sampling_apply`, `test_ragged_sequences::TestTheRefusals::test_the_table`.

**Part S's** (named by its builder, converted by part S's own steps): `test_data_preparation::
test_equal_to_ragged_on_real_parts_...`'s `assertIs(out[1], given[1])` (the TT supercore is selected, decision 142
(a)), and `test_packed_scales_are_the_ragged_ones` (also on the list above: it turns red in S and S converts it).

## 3. The evidence

Environment `t3toolbox` (Python 3.11, numpy 2.4, jax 0.10.2) unless named; the floor `tttt` (Python 3.9, numpy 1.22,
jax 0.4.30).

### 3.1 The suite and the tally

| check | command | result |
|---|---|---|
| each changed file alone, before and after its step (21 runs) | `pytest <file> -v -n 2` on the copy, tallied node by node against the base log | every file: the same nodes and subtest counts (`partT_progress.md`'s table) |
| the full suite on the converted copy | `PYTHONPATH=<copy> python -B -m pytest tests/ -v -n 2 -p no:cacheprovider` (log `k5/partT_suite_v.log.gz`) | **1,996 passed, 5 skipped, 1 xfailed, 92,294 subtests, 0 failed** (36:35) |
| its tally against the base (`k1/tally.py`; base `k4/partR_after_review_suite_v.log.gz`, the suite of `614676f9`: 1,991 passed, 5 skipped, 1 xfailed, 92,294 subtests) | by node, outcome and subtest count (`k5/partT_tally_base_vs_T.txt`) | **1,997 → 2,002 nodes; 5 differ, the 5 new `TestKpAtTTSlack` nodes; every base node the same** |
| by subtest label | (node, outcome, label) rows of both logs compared as multisets | **92,266 rows each; 0 differ** |
| the working tree against the copy | `diff -r -x __pycache__ tests <copy>/tests`, the same for `t3toolbox` | **identical, both**: the copy's run stands as the working tree's (no second run; the reviewer runs the final tree) |

### 3.2 The red set under the refusals

Part T has no shim of its own: the measurement is **the design's prototype library** (`k5/remake_proto.sh DIR r2`:
`proto_edit.py`, `_r1`, `_r2`, the refusals, the selection and the rules stated once) **with the working tree's
converted `tests/`** (copied whole; `diff -r` against the tree: identical), **the whole suite**, `-v -n 2` (log
`k5/partT_proto_suite_v.log.gz`, red list by `k5/red.py` in `k5/partT_proto_red.txt`): **93 failed lines, 1,989
passed, 5 skipped, 1 xfailed, 92,206 subtests passed** (47:05; the machine shared with another builder's runs for its
first part). **Coverage: all 2,002 nodes ran** (the tally against part T's own run finds the same 2,002 nodes).

**Its red set against the list, node by node** (red = a `FAILED` or `SUBFAILED` line): **22 red nodes: exactly the 21
of `k5/partT_LEFT_FOR_PARTS_S_AND_R.txt`, and part S's one named separately**,
`test_data_preparation::TestUniformUnscaleCoordinates::test_equal_to_ragged_on_real_parts_...`, red at
`self.assertIs(out[1], given[1])` (`proto_edit_r2.py` selects the TT supercore: decision 142 (a); part S's own step
converts it). **No red node off the list; every node on the list red.** The file-by-file runs over revision 1 of the
prototype (`partT_progress.md`) found the same nodes in each file part T changed.

### 3.3 The slow tier and the floor

Record: `k5/partT_slow_and_floor.txt`.

**The slow tier of the changed files**, serially, on the working tree:
`T3TOOLBOX_SLOW_TESTS=1 PYTHONPATH=$PWD python -B -m pytest tests/backend/test_uniform_curvature.py
tests/test_oracle_sweep.py -q -p no:cacheprovider`: **52 passed, 13,076 subtests, 0 failed** (23:34; 2 warnings): the
counts of K4 part T's run.

**The floor** (`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30; no subtests plugin, so subtests are not counted), each
file alone and serially on the working tree, the long ones last (`PYTHONPATH=$PWD python -B -m pytest <file> -q
-p no:cacheprovider`): the 20 changed test modules and the users of the two changed harnesses (`_derivative_data`,
`_fits`). **Every file passed (exit 0), none left out:** `test_jax_absent` 5; `test_jets` 24; `test_data_metric` 14;
`test_data_preparation` 29; `test_frontend_sampling` 12; `test_least_squares_oracle` 19; `test_oracle_data_space` 15;
`test_sampling_typed` 14; `test_transposes_typed` 5; `test_uniform_probing` 35; `test_engine_data_space` 16;
`test_sampling_functions` 22; `test_sampling_uniform` 20 (the 5 new nodes included); `test_manifold` 57;
`test_tucker_tensor_train` 81; `backend/test_uniform_fitting` 19; `backend/test_padded_start` 37;
`backend/test_zero_reference` 17; `backend/test_optimizer_display` 45; `backend/test_curvature` 76;
`backend/test_uniform_curvature` 43 passed, 2 skipped; `test_fitting` 43; `test_optimizers_frontend` 67 (2:56);
`backend/test_optimizers` 76 passed, 1 skipped (3:30); `test_oracle_sweep` 5 passed, 2 skipped (6:43); `test_dispatch`
108 passed, 1 skipped (25:50).

### 3.4 My reading of the diff

I read the whole diff of `tests/` (22 files) once. What I looked for, and found:
- **A fixture changed once and shared by many tests:** `UniformCase` (the sample and the probe data packed with
  `packing.pack_vectors`, the same call `pack_if_ragged` made on a ragged object: every uniform node of
  `test_sampling_uniform`); `_derivative_data._scale` (the form read by `packing.form_of`: the values reaching it are a
  ragged tuple or one array, read the same by both); `_fits.uniform` (a packed-sample batch passed through: §1).
  `TestTheUniformEdgeOfOne.uniform_sample` is a method used at each uniform call; `TestKpAtTTSlack`'s class attributes
  are read by its own three tests, unchanged for probe.
- **A packed result compared with its padding, or with itself:** none. Every converted comparison reads the real modes
  against the same reference as before (the ragged twin, the ragged engine per element, the dense probe): the typed
  laws compare `unpack_vectors(z, SHAPE)` as the mirror's tuple was compared; the transposes' outputs are blocks as
  before; the padding checks that existed (`_assert_hygiene`, `check_real_and_zero`, the zero-padding asserts) are
  unchanged.
- **`unpack_vectors` with mode sizes that are not the object's:** one call, `test_sampling_typed._unpacked`, with
  `SHAPE`, the mode sizes `_upoint` and `_uframe` are built from.
- **A `subTest` label changed:** none (`git diff HEAD -- tests | grep '^[-+] .*subTest'` finds nothing; the label tally
  is equal).
- **A line re-flowed without need:** none found. Each re-flowed call is one the conversion pushed over 120 columns
  (`test_engine_data_space`'s calls with `pk(...)` and `sample_u`, `test_sampling_typed`'s and
  `test_transposes_typed`'s table rows); comment columns kept (`test_sampling_functions`' "the good call runs"). No new
  line passes 120 columns.
- **A pack at an `N` that is not the frame's:** none (§1, "Where").

## 4. Departures and decisions

- The 4 nodes the design classed T and part T leaves (§2): their subject is the old form.
- `remake.sh` requires `TREE=` (the orchestrator's instruction).
- `TestKpAtTTSlackEntries` drops the inherited second control by `= None` rather than restructuring the probe class into
  mixins: the probe class's three nodes keep their names and bodies.

## 5. What the claim is

That a converted test passes on the unchanged library does not by itself show it was not weakened. The evidence is: the
counts (the tally, every node's outcome and subtest count, and every subtest label, equal to the base run's); my reading
of the whole diff (§3.4); the red set under the refusals, every red node on the left list and every node on it red
(§3.2); and, the reviewer's, the values each test computes on the real modes and the mutants run with the tests before
and after.

`typ.Any`: part T touches no signature.
