# K4 part T: handover (the conversion by the part T implementer; on the tree, the evidence and this handover by its closer)

2026-12-03, on `k4-wip` (`HEAD` `59bb7b11`; the library and tests are part A's commit `b5be7453`). Part T is in the
working tree, uncommitted: **18 files under `tests/` (243 lines added, 122 removed); nothing under `t3toolbox/`,
`docs/` or `examples/`.** The conversion is part T's implementer's (`k4/partT_progress.md`, its file table and counts;
the 15 step scripts `k4/steps/stepT_*.py` with `_editT.py`); applying it to the tree, one change after part T's review
(§1), the evidence, the reading of the diff and this handover are mine. Scratch: `scratchpad/k4_fix_and_T/`.

**How part T is made, and how to make it again.** `k4/steps/remake.sh` now starts from part A's commit (`BASE`
overrides): from `b5be7453`, the 15 steps alone,

    cd dev/graded_messages/implementation/k4/steps
    TREE=<dir> ./remake.sh T_derivative_data T_uniform_probing T_frontend_sampling T_data_preparation T_typed \
        T_uniform_tucker_tensor_train T_fits T_fitting T_oracle_sweeps T_optimizers_frontend T_dispatch \
        T_ragged_sequences T_sharing T_aligned_padded_frame_frontend T_jax_absent

give `t3toolbox/` and `tests/` identical to the working tree (`diff -r`, checked after the last change);
`BASE=b5be7453^ ./remake.sh A1 A2 A3 A3_tests A4 A5 T_...` gives both parts (checked; `BASE=b5be7453^` with `A1` to
`A5` alone gives `b5be7453`'s tree, checked). On the working tree the steps ran in that order with the repository's
root.

## 1. What part T changed

By class, as `k4/partT_progress.md`'s table and its section "The 117 by class and where" record (every file's
before/after counts are there): of the red list's 117 nodes, **105 converted, 1 converted in part, 10 left for
part R, 1 part A's**; plus the masked node (F14, `test_frontend_sampling::TestTheChecks::
test_an_integer_order_raises_a_type_error`), converted.

| class (red list) | nodes | converted in T | left for R |
|---|---|---|---|
| ragged sample to a uniform method (CALL-U) | 49 | 43, and 1 in part (uniform_probing 30, dispatch 5, frontend_sampling 2 + 1 in part, typed 4, utt 1, data_preparation 1) | 5 (uniform_fitting's 3 mirroring, frontend_sampling's malformed-sample rows, data_preparation's wrong-form scales), and the case of the node converted in part |
| backend batch at a frontend entry (CALL-B) | 47 | 46 (fitting 22, optimizers_frontend 13, dispatch 10, ragged_sequences 1) | 1 (ragged_sequences' dtype test: M3) |
| ragged batch on a uniform point (PACK) | 10 | 10 (optimizers_frontend 5, fitting 3, aligned 1, sharing 1) | 0 |
| tuple or list index to a uniform method (I1) | 3 | 1 (utt `test_entries`, `pack_index`) | 2 (mirroring) |
| the oracle sweeps | 3 | 3 | 0 |
| jax_absent's scripts | 2 | 2 | 0 |
| the hand-built packed batch (B1); the user's batch type | 2 | 0 | 2 (EXPECT) |
| the class identity | 1 | 0 | 0 (part A's) |

**Where:** at the call, in the test (the shared sample stays ragged for the ragged twin; the uniform call gets
`PackedVectors.pack(s, N=..., order=...)`, a probe-type result is read `.unpack()`); two harnesses: `tests/
_derivative_data.py` packs for a uniform object at its own call (one bare packed array passed on as given, so that
`test_uniform_fitting`'s mirroring tests stay tests of the old form, and red in part R) and `tests/_fits.py` gains
`frontend_batch(batch, x=None)` (the frontend batch of the same members, packed to `x.N` for a uniform point when its
sample is ragged), used by `old_model`, `test_fitting`'s `_model`/`_pair`, `test_dispatch`'s `_fmodel`, the two O2
sweeps and `test_optimizers_frontend`'s frontend calls; the backend twins keep the backend batch.

**Changed by me after part T's review (one file):** `test_frontend_sampling::TestEachMethodIsItsBackendFunction::
test_the_uniform_classes`. As converted, its cases labelled `ragged` and `packed` both passed a `PackedVectors` (of the
same array), and two branch-specific type checks had become one. The `ragged` case tests the old form's acceptance (the
design's §5.2: such a test is not converted into a test of something else), so it is **restored as it was** (the
ragged sample to the uniform methods, a probe result asserted a `tuple`); only the `packed` case is converted
(`PackedVectors(su, x.shape)`, a probe result asserted a `PackedVectors`, compared `.unpack()`). The node goes to the
left list. Made in `stepT_frontend_sampling.py` (its docstring says so); on the tree the file was taken back to `HEAD`
and the changed step run on it; the file alone rerun (§3.1).

## 2. What is left to part R, by node

`k4/partT_LEFT_FOR_PART_R.txt` (node | class | reason | what part R does with it): **13 nodes.** The 10 recorded by
part T's implementer's runs, and three added after part T's review:
- `test_oracle_sweep.py::TestO2ModelOracleSweep::test_full_sweep`: `oracle_sweeps/sweep_models.py:161` reads a
  uniform probe model's `jacobian` as one bare array (`np.asarray`, `[i]`, the padding checked zero); part R wraps it
  as a `PackedVectors`. It cannot be converted on part A's library, and the shim does not model the wrapping, so no
  run can show it red before part R. **Scan** of every reader of a model's `residual` or `jacobian` in `tests/`,
  `examples/`, `docs/` (28 sites in `tests/`, none in the other two): the others are ragged frontend models
  (`test_fitting`, `test_dispatch`, `test_optimizers_frontend`) or backend models (`backend/test_curvature`,
  `backend/test_optimizers`, `backend/test_uniform_curvature`); this is the only frontend uniform probe reader.
- `test_frontend_sampling.py::TestEachMethodIsItsBackendFunction::test_the_uniform_classes` (§1): its `ragged` case
  becomes the refusal's row.
- `test_optimizers_frontend.py::TestReview4aChecks::test_frame_on_a_corewise_geometry_raises_structurally`: not
  changed by part T; it hands a uniform point a ragged batch and would stay green after part R only because
  `local_model` checks `frame=` before the batch. Part R gives it a packed batch, so it tests its subject.

## 3. The evidence

Environment `t3toolbox` (Python 3.11, numpy 2.4, jax 0.10.2) unless named; the floor `tttt` (Python 3.9, numpy 1.22,
jax 0.4.30).

### 3.1 The suite and the tally

| check | command | result |
|---|---|---|
| the full suite on the converted tree (before §1's change) | `PYTHONPATH=$PWD python -B -m pytest tests/ -v -n 2 -p no:cacheprovider` (log `k4/partT_suite_v.log.gz`) | **1,971 passed, 5 skipped, 1 xfailed, 92,043 subtests, 0 failed** (39:23) |
| its tally against part A's after-review run (`k1/tally.py`, `k4/partA/partA_after_review_suite_v.log.gz`) | by node, outcome and subtest count | **1,977 nodes both; 0 nodes differ** |
| §1's change: `tests/test_frontend_sampling.py` alone, `-v -n 2`, tallied against the same nodes of part A's log | | 12 passed, 142 subtests; **0 nodes differ** |

The full suite was not rerun after §1's one-file change (as agreed: the file alone, and the reviewer's own suite run on
the final tree stands as the run after the last change).

### 3.2 The shim

`k4/partT_shim.py` (part R's refusals approximated: U1 to U3 at `_accept_packed` and `unscale_coordinates`, I1 to I3
at the uniform entries methods, E1 and E2 at `prepare_batch`, lifted inside the 2026.5.0 translation; each refusal's
words start `K4SHIM`) on a scratch copy of the working tree's `t3toolbox/` and `tests/` after §1's change (the tests
identical to the tree's), **the whole suite**, `-v -n 2` (log `k4/partT_shim_suite_v.log.gz`): **33 failed lines,
1,964 passed, 5 skipped, 1 xfailed, 92,004 subtests passed** (32:57). **Coverage: every one of the 1,977 nodes ran
with the shim in place** (the tally finds the same 1,977 nodes as part A's run); no failure is the instrumentation's
own. The shim does **not** model the frontend `LocalModel`'s residual and jacobian wrapping, the translation's
packing at `x0.N`, U7, or the texts.

**Its red set against the left list, node by node** (red = a `FAILED` or `SUBFAILED` line): **11 red nodes, every one
on the list**: the implementer's 10 (`backend/test_uniform_fitting` x3, `test_data_preparation` x1,
`test_frontend_sampling::test_a_malformed_sample_raises`, `::test_entries_takes_no_order_and_converts_a_nested_list`,
`test_optimizers_frontend` x2, `test_ragged_sequences` x2) and `test_frontend_sampling::test_the_uniform_classes`
(its restored `ragged` case, §1). **No red node off the list.** On the list and not red: exactly the two the shim
cannot show, `TestO2ModelOracleSweep::test_full_sweep` (the model's wrapping, not modelled) and
`test_frame_on_a_corewise_geometry_raises_structurally` (green after part R by the order of two checks; §2). The
implementer's runs, which made the 10, ran the shim on the changed files only (13 files, the sweeps, six harness
users); this run is the whole suite's measurement.

### 3.3 The slow tier and the floor

**The slow tier of the changed sweeps**, serially, on the working tree after §1's change:
`T3TOOLBOX_SLOW_TESTS=1 PYTHONPATH=$PWD python -B -m pytest tests/test_oracle_sweep.py
tests/backend/test_uniform_curvature.py -q -p no:cacheprovider`: **52 passed, 13,076 subtests, 0 failed** (23:09;
2 warnings). Record: `k4/partT_slow_and_floor.txt`.

**The floor** (`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30; no subtests plugin, so subtests are not counted), each
file alone and serially (`PYTHONPATH=$PWD python -B -m pytest <file> -q -p no:cacheprovider`), after §1's change: the
13 changed test modules (the three sweep modules run as `test_oracle_sweep.py`) and the users of the two changed
harnesses. **Every file passed (exit 0), none left out:** `test_uniform_probing` 35; `test_frontend_sampling` 12;
`test_data_preparation` 29; `test_sampling_typed` 14; `test_transposes_typed` 5; `test_uniform_tucker_tensor_train`
61; `test_fitting` 43; `test_oracle_sweep` 5 passed, 2 skipped (the slow tier; 6:38); `test_optimizers_frontend` 67
(2:56); `test_ragged_sequences` 20 (56 warnings); `test_sharing` 78; `test_aligned_padded_frame_frontend` 12;
`test_jax_absent` 5; `backend/test_uniform_fitting` 19; `backend/test_curvature` 76; `backend/test_optimizer_display`
45; `backend/test_optimizers` 76 passed, 1 skipped (3:25); `backend/test_padded_start` 37;
`backend/test_uniform_curvature` 43 passed, 2 skipped; `backend/test_zero_reference` 17; `test_dispatch` 108 passed,
1 skipped (25:48).

### 3.4 My reading of the diff

I read the whole diff of `tests/` once (18 files), after §1's change. What I looked for, and found:
- **A fixture changed once and shared by many tests:** `TestFrontendSwitchNewton.setUp`'s `self.batch` is now
  `F.frontend_batch(batch)` (ragged); every use of it in the class is a ragged frontend optimizer call (checked: lines
  of `newton_cg(t3m.MANIFOLD, ...)` only). `TestReview4aChecks`' `self.batch` is unchanged (a ragged batch); its uniform
  uses pack it at the call (`self.batch.pack(N=...)`), but `test_frame_on_a_corewise_geometry_raises_structurally`
  (§2). `TestOneKindAndOrderPerFit` packs `batch` and `other` per layer before the subtests; the draw takes from the
  packed batch, as the uniform layer's draws should.
- **A comparison that got weaker:** none found. Every converted probe comparison reads the result `.unpack()` and
  compares the real modes with the same reference as before (the ragged method, the dense oracle, the backend
  function); the uniform `apply`/`entries` results are unchanged arrays; no comparison moved to `.array` against a
  padded thing. The `_equal_supercores(v.probe(pw).unpack(), d.probe(pw).unpack())` row compares the same real parts
  the ragged outputs held. The one loss of an assertion was §1's, restored.
- **A `subTest` label changed:** none (the tally's subtest counts are equal per node, and the labels in the diff are
  untouched; §1's case labels now describe their calls again).
- **A line re-flowed without need:** none found; each re-flow is a line the conversion pushed over 120 columns (the
  `_switch_problem` call, the `newton_cg` calls with `F.frontend_batch(...)`, `test_dispatch`'s `assert_jit_jax`
  calls). `o1_uniform.py` keeps 8 converted one-line checks over 120 columns, as their originals were (`_editT.py`).
- **Packing moved out of `jit`** (the reviewer's note): `test_dispatch`'s five uniform `jit` nodes now pack outside the
  trace and pass the `PackedVectors` in (traced array, static sizes), so the frontend's packing of a ragged sample no
  longer runs under `jit` there; part R deletes that path.
- Every `N=` given to `PackedVectors.pack` is the object's own (`x.N`, `v.frame.N`, the fixture's `6`, `max(SHAPE)`
  for the typed tables' `_uframe`/`_upoint`), so a wrong width would be U5's refusal, not a silent pass.

## 4. Departures and decisions

- §1's restoration (part T's review, point 3), and the three nodes added to the left list (points 1, 3, 4).
- `remake.sh` starts from part A's commit (the orchestrator's instruction); `partT_progress.md`'s reproduction line says
  so.
- The floor runs include the harness users (not only the files part T changed), since `tests/_derivative_data.py`
  and `tests/_fits.py` changed under them.

## 5. What the claim is

That a converted test passes on part A's library does not by itself show it was not weakened. The evidence is: the
counts (the tally, every node's outcome and subtest count equal to part A's run); my reading of the whole diff (§3.4);
the shim's red set against the left list (§3.2); and, the reviewer's, the values each test computes on the real modes
and the mutants run with the tests before and after.

`typ.Any`: part T touches no signature.
