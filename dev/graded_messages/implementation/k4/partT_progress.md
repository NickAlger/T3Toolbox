# K4 part T: progress (kept current after every file)

The implementer of part T, from 2026-12-03 ~02:00 CT. Scratch: `scratchpad/k4_partT/` (`A` = `remake.sh A1 A2 A3
A3_tests A4` from `git archive HEAD`, identical to the working tree's `t3toolbox/` and `tests/` by `diff -r`; `T` = `A`
+ the part-T steps; `AS`, `TS` = `A`, `T` + the part-R shim `k4/partT_shim.py`; `run.sh TREE LOG FILES` one light
`-v -n 2` run; `reds.py LOG` the red nodes of a log; logs in `logs/`).

**After part T's review (the closer, 2026-12-03; `../K4_partT_HANDOVER.md` §1, §2):** `test_frontend_sampling::test_the_uniform_classes`'s `ragged` case restored as it was (only the `packed` case converted; the node left for part R), and three nodes added to the left list (now 13): that node, `test_oracle_sweep::TestO2ModelOracleSweep::test_full_sweep` (a reader of a uniform probe model's jacobian as a bare array; not visible to the shim), `test_optimizers_frontend::TestReview4aChecks::test_frame_on_a_corewise_geometry_raises_structurally` (unchanged by T). The table below is the implementer's, before that.

**How the left-for-R list is made: by a run.** `k4/partT_shim.py` approximates part R's refusals on a copy (U1 to U3
at `_accept_packed` and `unscale_coordinates`, I1 to I3 at the uniform entries methods, E1 and E2 at `prepare_batch`,
both lifted inside a call the 2026.5.0 translation rewrote). Each converted file is run on `T` (must equal `A`: passed,
subtest count) and on `TS` (the nodes still red there are left for part R, each with its reason). Checked first: the
shim on `A` reproduces the red list's 30 nodes of `test_uniform_probing` exactly.

**Steps** (`k4/steps/`, in `remake.sh`'s order after part A's): `T_derivative_data`, `T_uniform_probing`, `T_frontend_sampling`, `T_data_preparation`, `T_typed`, `T_uniform_tucker_tensor_train`, `T_fits`, `T_fitting`, `T_oracle_sweeps`, `T_optimizers_frontend`, `T_dispatch`, `T_ragged_sequences`, `T_sharing`, `T_aligned_padded_frame_frontend`, `T_jax_absent` (the list is complete: every file of the red list has its step)

**Reproduction (on the tree, 2026-12-03, after part A's commit `b5be7453`):** `remake.sh` now starts from `b5be7453`, so `TREE=<dir> ./remake.sh T_derivative_data ... T_jax_absent` (the 15 steps alone) gives the working tree's `t3toolbox/`, `tests/`, `examples/` (`diff -r`); `BASE=b5be7453^ ./remake.sh A1 A2 A3 A3_tests A4 A5 T_...` both parts. Before the commit, as checked by part T's implementer: `TREE=<dir> ./remake.sh A1 A2 A3 A3_tests A4 T_derivative_data T_uniform_probing
T_frontend_sampling T_data_preparation T_typed T_uniform_tucker_tensor_train T_fits T_fitting T_oracle_sweeps
T_optimizers_frontend T_dispatch T_ragged_sequences T_sharing T_aligned_padded_frame_frontend T_jax_absent` from
`git archive HEAD` gives `t3toolbox/` and `tests/` identical to `T` (`diff -r`). Part T changes 18 files under
`tests/` (the two harnesses `_derivative_data.py`, `_fits.py`; three sweep modules; 13 test files); nothing under
`t3toolbox/`, `docs/`, `examples/`. On the working tree the steps run after part A's commit; part A's review changing
`test_optimizers_frontend.py` or `test_aligned_padded_frame_frontend.py` near the converted lines would make a step's
assertion fail loudly (rerun, adjust).

| file | red-list nodes (class) | converted where | left for R | A (before) | T (after) | TS (shim) |
|---|---|---|---|---|---|---|
| `tests/_derivative_data.py` (harness, both layers) | (feeds nodes in several files) | at the call inside the harness: a uniform object gets a ragged jet as `PackedVectors.pack(jet, N=obj.N, order=(n,))`, a ragged probe residual likewise, a probe result back as `.unpack()`; **one bare packed array is passed on as given** (wrapping it would make `test_uniform_fitting`'s mirroring test a test of the harness; first written with that wrapping, revised) | - | | | |
| `tests/test_uniform_probing.py` | 30 (CALL-U) | at each uniform call (the samples are shared with the ragged comparison): `ut3.PackedVectors.pack(ww, N=v.frame.N / xu.N)`, a probe `c` likewise, probe results `.unpack()`; the derivative classes through the harness | none | 35 passed, 418 subtests | 35 passed, 418 subtests | 35 passed, 0 red |
| `tests/test_frontend_sampling.py` | 5 (4 CALL-U, 1 I1) + the MASKED node | at the uniform calls (`ww` shared with the ragged calls): `test_the_uniform_classes` (both sample forms kept as two labelled cases: `PackedVectors.pack(s, N=6, order=order)` and `PackedVectors(su, x.shape)`; a probe result asserted a `PackedVectors`, compared `.unpack()`), `test_a_direction_is_a_pair_of_core_sequences`, `test_unsummed_sums_to_the_default`, and the masked `test_an_integer_order_raises_a_type_error` (now reaches the engine's order check: `sampling_variables: order is the jet shape ...`, checked by a script) | 2: `test_a_malformed_sample_raises` (refusal rows), `test_entries_takes_no_order_and_converts_a_nested_list` (I1 mirroring) | 12 passed, 142 subtests | 12 passed, 142 subtests | the 2 left, red |
| `tests/test_data_preparation.py` | 2 (CALL-U) | `test_the_method_equals_the_function_and_the_ragged_method`: the method gets `PackedVectors.pack(self.scales, N=ux.N)` (the backend function and the ragged method keep the ragged scales) | 1: `test_the_methods_raise_on_scales_of_the_wrong_form` (refusal words of ragged scales; the design's list) | 29 passed, 143 subtests | 29 passed, 143 subtests | the 1 left, red |
| `tests/test_sampling_typed.py`, `tests/test_transposes_typed.py` | 2 + 2 (CALL-U) | at the three frontend uniform rows of each table (the sample and residual are shared with the ragged rows and moved by the laws): a file helper `_pv(value, order)` = `PackedVectors.pack(value, N=max(SHAPE), order=order)` for a tuple or list, one array as given; `_ragged(z)` = `.unpack()` of a probe-type result (sampling_typed) | none | 19 passed, 709 subtests (both files) | 19 passed, 709 subtests | 19 passed, 0 red |

| `tests/test_uniform_tucker_tensor_train.py` | 2 (1 CALL-U, 1 I1) | at the uniform calls: `test_entries` `packing.pack_index(idx)` (the I1 fix; the ragged call keeps the list), `test_apply_and_probe` `PackedVectors.pack(vecs, N=ux.N)`, probe `.unpack()` | none | 61 passed, 401 subtests | 61 passed, 401 subtests | 61 passed, 0 red |
| `tests/backend/test_uniform_fitting.py` | 3 (mirroring) | nothing (the three are part R's, the design's §5.2 list); the harness change keeps the file green | 3: the `TestUniformSamplingMirror` tests | 19 passed, 16 subtests | 19 passed, 16 subtests | the 3 left, red |
| `tests/_fits.py` (harness, backend) | (feeds `test_fitting`, the sweeps, `test_dispatch`, `test_optimizers_frontend`) | keeps the backend class; a new harness function `frontend_batch(batch, x)`: the frontend batch of a backend batch's members, `pack(N=x.N)` for a uniform point when the sample is ragged (an entries index given as one array is the packed form already: handed over as it is); `old_model` hands `local_model` that batch. **Against the design's §5.2:** `old_model` alone does not cover `test_fitting`'s 22 (they reach `local_model` through `test_fitting`'s own `_model`/`_pair` on `old_vocabulary`'s batch), hence the shared function | - | | | |
| `tests/test_fitting.py` | 25 (22 CALL-B, 3 PACK) | CALL-B at `_model` and `_pair`'s frontend call (`F.frontend_batch(batch, x)`; `_pair`'s backend twin keeps the backend batch); PACK at the uniform call (`batch.pack(N=x.N)`; the ragged twin keeps the ragged batch) in `test_uniform_regularizer`, `test_from_frame_is_from_point_without_the_orthogonalization`, `TestUniformLayerLocalModel::test_same_frame_guard` | none | 43 passed, 238 subtests | 43 passed, 238 subtests | 43 passed, 0 red |
| `tests/oracle_sweeps/` (`test_oracle_sweep.py`) | 3 (O1 uniform CALL-U; O2 and the exact sweep CALL-B) | `o1_uniform.py` at each uniform call (`pw = PackedVectors.pack(ww, N=ux.N)` / `U.N` made once per `W`, `pzt`, `pztk`, probe results `.unpack()`; 8 converted one-line checks stay over 120 columns as their originals were, `_editT.py`); `sweep_models.build_model` and `sweep_exact.build_exact_model` give `local_model` `F.frontend_batch(batch, x)` | none | (part A's log) 5 passed, 2 skipped, 12,790 subtests | 5 passed, 2 skipped, 12,790 subtests (5:52) | the 3 red-list nodes: 3 passed, 6,706 subtests, 0 red (4:24); the slow tier not run |
| `tests/test_ragged_sequences.py`, `tests/test_sharing.py`, `tests/test_aligned_padded_frame_frontend.py`, `tests/test_jax_absent.py` | 3 + 1 + 1 + 2 | ragged_sequences: `test_newton_cg`'s batch made as the frontend batch (CALL-B); sharing: the helper `_apply_model` packs for a uniform `x` (PACK); aligned: `batch.pack(N=start.N)` at the uniform frontend call (PACK); jax_absent: in the script strings, the frontend `local_model` gets a frontend batch of the same members (CALL-B), the uniform `unscale_coordinates` a `PackedVectors` (CALL-U) | 2 (ragged_sequences): `test_the_frontend_takes_either_form` (I1 mirroring), `test_a_dtype_that_is_not_an_integer_one_is_refused` (its frontend subtest's expectation changes: M3) | 115 passed, 1,085 subtests (the four) | 115 passed, 1,085 subtests | the 2 left, red; the rest green |
| `tests/test_optimizers_frontend.py` | 20 (13 CALL-B, 5 PACK, 2 EXPECT) | CALL-B at each frontend optimizer call of an `old_vocabulary` batch (`F.frontend_batch(batch, x)`; the backend twin keeps the backend batch; `TestFrontendSwitchNewton.setUp`'s batch converted where made, every use frontend); PACK at the uniform call (`pack(N=x.N)`; the draws of the uniform layer take from the packed batches) | 2: `test_the_batch_is_checked_unless_packed_for_a_uniform_point`, `test_a_user_batch_without_a_draw` (EXPECT; part A's) | 67 passed, 153 subtests | 67 passed, 153 subtests | the 2 left, red |

| `tests/test_dispatch.py` | 15 (10 CALL-B, 5 CALL-U) | CALL-B at `_fmodel` (`F.frontend_batch(batch, x)`) and `build_on_W`'s `local_model` call; CALL-U: the uniform methods under `jit` get `PackedVectors` passed into the jitted function (traced array, static sizes) made from the same jax arrays, in place of the members one by one; `test_jit_uniform_derivatives` through the harness (packs inside `jit`) | none | (part A's log) 109 passed, 890 subtests | 109 passed, 890 subtests (18:57) | 109 passed, 890 subtests, 0 red (18:04) |
| the other users of the two harnesses (`backend/test_curvature`, `test_optimizer_display`, `test_optimizers`, `test_padded_start`, `test_uniform_curvature`, `test_zero_reference`) | none (not on the red list) | unchanged; run because they call `_derivative_data` with uniform objects | none | (part A's log) 294 passed, 3 skipped, 2,796 subtests | 294 passed, 3 skipped, 2,796 subtests | the same, 0 red |
## The 117 by class and where (counted from the table; the red list's classes, `k4/red_proto.txt`)

| class (red list) | nodes | converted in T | left for R | other |
|---|---|---|---|---|
| ragged sample to a uniform method (CALL-U) | 49 | 44 (uniform_probing 30, dispatch 5, frontend_sampling 3, typed 4, utt 1, data_preparation 1) | 5 (uniform_fitting's 3 mirroring, frontend_sampling's malformed-sample rows, data_preparation's wrong-form scales) | |
| backend batch at a frontend entry (CALL-B) | 47 | 46 (fitting 22, optimizers_frontend 13, dispatch 10, ragged_sequences 1) | 1 (ragged_sequences' dtype test: M3) | |
| ragged batch on a uniform point (PACK) | 10 | 10 (optimizers_frontend 5, fitting 3, aligned 1, sharing 1) | 0 | |
| tuple or list index to a uniform method (I1) | 3 | 1 (utt `test_entries`, `pack_index`) | 2 (frontend_sampling's nested list, ragged_sequences' either form: mirroring) | |
| the oracle sweeps | 3 | 3 | 0 | |
| jax_absent's scripts | 2 | 2 | 0 | |
| the hand-built packed batch (B1) | 1 | 0 | 1 (EXPECT; part A converted it by flow) | |
| the class identity | 1 | 0 | 0 | converted in part A |
| the user's batch type | 1 | 0 | 1 (EXPECT; `_NoDrawBatch`) | |
| **total** | **117** | **106** | **10** | **1** (part A) |

Plus the MASKED node (F14), `test_frontend_sampling::TestTheChecks::test_an_integer_order_raises_a_type_error`,
converted. Each "left for R" node is red on `TS` (the shim) and green on `T`; every converted node of a file is green on
both (the per-file rows above).

## Findings (for the orchestrator)

1. **Part A's `_require_packed` (the final refuser U1 to U3) crashes building its message when `order` is not a tuple**
   (minor; it shows only after part R): `jets = ', order=%r' % (tuple(order),) if order else ''` with an integer
   `order` raises `TypeError: 'int' object is not iterable` (reproduced on the shimmed copy: `xu.probe(ragged_ww, 2)`).
   Still a `TypeError`, so `test_an_integer_order_raises_a_type_error` would pass for that accidental reason; the
   converted test gives a `PackedVectors` and reaches the engine's order check. Part R: read the order
   (`contractions._read_order`) before the message, or format it with `%r` of the order as given.

2. **The design's §5.2 on `tests/_fits.py`:** "only `old_model`'s hand-over changes ... which covers the 22 of
   `test_fitting` and the three sweeps": the 22 (and the sweeps, `test_dispatch`, `test_optimizers_frontend`) reach
   the frontend through `old_vocabulary`'s backend batch at their own call sites, not through `old_model`. Converted
   by flow with one shared harness function, `_fits.frontend_batch(batch, x)`, called at each frontend call.

## Not run under the light-runs rule (for the orchestrator, after part A's commit)

- The full suite on the converted tree (`-v -n 2`) and the tally against `k4/partA/partA_final_suite_v.log.gz`: every
  file part T changes was run alone on `T` (the table: each equal to part A's passed and subtest counts), but not the
  suite as a whole.
- The shim over the whole suite (`T` + `k4/partT_shim.py`): it would confirm that no node outside the red list turns
  red under part R's refusals (run here: the 13 changed test files, the sweeps' 3 nodes, and the six other harness
  users; red exactly the 10 nodes of `partT_LEFT_FOR_PART_R.txt`).
- The slow tier of the sweeps (`T3TOOLBOX_SLOW_TESTS=1`; `sweep_exact` and `sweep_models` changed, `o1_uniform` runs in
  the always-on tier only) and the floor (`tttt`) on the changed files.
- The values each converted node computes on the real modes (the reviewer's witness), and mutants.
- No module doctest, page or example changes in part T (the 10 module doctests that break are library docstrings,
  part R's texts).
