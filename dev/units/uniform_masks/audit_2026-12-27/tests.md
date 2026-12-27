# The old tests against the new uniform code

Branch `uniform-masks`, library and tests as committed at dc3fade99, 2026-12-27. Read-only. While this ran, someone was editing `t3toolbox/uniform/` in the working tree; every run reported here is on a pinned copy of dc3fade99, so the later edits are not judged.

**[run]** marks what was run. Scripts and copies: `audits/trial/` (the adapter `bundled.py`, the ported files `t/`, the fault trial `mutate.py`), `audits/tests_work/` (`scan.py`, `classify.py`).

## The short answer

- **Nothing computed wrongly was found.** 29 old test files (three of them only in part) were run against the new package through one adapter of 341 lines [run]. Every numerical comparison that reached the new code passed. What failed is listed under "The trial": refusals with other words, features that are not there yet, four promises that changed, and fits.
- **But the new tests by themselves do not hold the new code to the old standard.** 24 single faults were put into a copy of the new package, each where reading suggested a gap. The new tests saw 1 of 24; the package's own doctests saw the same one. The old tests, through the adapter, saw all 23 for which one was run [run]. The faults were chosen, not sampled, so 1 of 24 is not a detection rate: it shows that these gaps are real.
- **The cheap way to close most of it is to keep the old files and run them on both**, through the adapter, and not to rewrite them.

| Category | Methods | Share |
|---|---|---|
| covered | 236 | 20% |
| weaker | 125 | 10% |
| not covered | 203 | 17% |
| protects the backend | 425 | 36% |
| waits | 186 | 16% |
| not applicable | 16 | 1% |
| **all that reach an old class** | **1191** of 3191 in `tests/`, in 69 files | |

The scan counts a method if its body, its `setUp` or a helper it calls names an old class. So "protects the backend" includes the ragged halves of two-layer files and methods that only share a `setUp` (76 in `test_dispatch.py`). The category of each method is a judgement from reading; borderline cases between "covered" and "weaker" could move by a few tens in all.

One thing to keep in mind about "not covered": for most of these the computation is a backend function that both classes call. Today the old tests protect it. On the day the old classes go, they stop, unless they were ported first.

## The gaps that matter most

"Fault" is the fault put into the copy; none of these was seen by the new tests or doctests, and each but the last was seen by an old test, run through the adapter [run].

| # | Property without protection in the new code | Old test (`tests/`) | Fault not noticed |
|---|---|---|---|
| 1 | **Phantom rank: exact output masks.** The four orthogonalizations can return masks that claim every Tucker slot, and no new test or doctest notices. `testing_strategy.md` calls this the blind spot, and asks for this check of every uniform operation. For `t3svd` it is seen; for the sweeps, `retract` (only an upper bound) and the T3 of a tangent there is no exact comparison | `test_uniform_tucker_tensor_train.py::TestExactOutputMasks` (5), `test_uniform_manifold.py::TestExactMasks::test_doubled_masks`, `::TestRetract::test_stacks` | yes |
| 2 | **Preconditions of the geometries.** With the check removed, a frame that is not orthonormal is accepted by `project_ambient`, `transport`, shared `riesz` and shared `project_ambient`, and a vector at another frame by `retract`. The old test is a table of 29 broken conditions, each refused in safe mode only | `test_properties.py::TestTheGeometriesRefuse::test_each_broken_condition_is_refused_in_safe_mode_only`, `test_uniform_base_point_cotangent.py::TestGuards` | yes, 5 faults |
| 3 | **`sharing=`** in `minimal_ranks`, `has_minimal_ranks`, `frame_minimal_ranks`, `tangent_space_dimension`, `rank_adjustment_sweep`; grouped `t3svd` truncated, on a stack, with junk | `test_sharing.py::TestTiedArithmeticAndCounts` (5), `::TestUniformShared` (6) | yes, 5 faults |
| 4 | **Boundary arguments of the plain T3**: `norm` with a right argument, the value of `inner` with open legs or a matrix, `allclose` with any, `rank_adjustment_sweep` on wide legs | `test_boundary_arguments_ut3.py::TestInnerAndNorm` (2), `::TestOrthogonalityClaims` (3), `test_uniform_legs.py::TestALegIsAsWideAsThePadding::test_inner`, `::TestWhereTwoLegsMeet` (5), `test_uniform_direct_sum.py::TestAllclose` (5) | yes, 2 faults |
| 5 | **Messages and closing vectors in sampling.** Only `apply(..., incoming_left='open')` is tested. `entries` with any, `incoming_right`, vectors, one per sample, and all of them in the corewise transposes: nothing | `test_uniform_legs.py::TestALegIsAsWideAsThePadding::test_sampling`, `::test_transposes`, `test_sampling_boundary.py::TestTransposes::test_the_uniform_transposes` | yes, 3 faults |
| 6 | **Jets (`order=`) in the corewise transposes, tangents and Hessians**, and in the probe transpose at a frame. Dropping `order` goes unnoticed | `test_uniform_probing.py::TestUT3CorewiseTransposeDerivatives` (3), `::TestUT3DerivativeHardening` (4), `test_packed_frontend.py::TestEveryUniformMethod::test_ut3_methods` | yes, 2 faults |
| 7 | **jit of most functions.** New: about ten functions and one Gauss-Newton product per geometry. Not: `retract`, `project_ambient`, `transport`, `randn`, `entries`, `probe`, the squashes, all conversions, the checkers, the Hessians, traced closing vectors, jets. Through the adapter these all pass | `test_dispatch.py::TestDispatch::test_jit_uniform`, `_geometry`, `_probing`, `_derivatives`, `_boundary_arguments`, `test_jit_cross_layer_fv_converters`, `test_jit_boundary_arguments` | not tried |
| 8 | **Equal masks rebuilt do not recompile**; a gradient through `norm` and `inner` is finite on padded arrays and agrees with a difference quotient. Both hold by hand [run] | `test_dispatch.py::TestDispatch::test_mask_rebuild_does_not_recompile`, `test_uniform_weighted.py::TestUniformNormGradients` | not tried |
| 9 | **Rank-deficient points**: the frame is orthonormal and loses no direction at a padded warm start, once wrong in 60 of 60 trials | `test_uniform_tangent_vectors.py::TestPadSafeFrame` (4), `test_genuine_end_cores.py::TestUniformClosed::test_a_rank_deficient_and_a_non_minimal_point` | shared backend |
| 10 | **Degenerate sizes**: one mode, rank 0, a stack that mixes a zero and a nonzero point. Every new test has `d = 3`, but for pieces cut from it | `test_uniform_manifold.py::TestDoubledRankToDense::test_one_mode`, `::test_the_zero_tensor`, `test_uniform_tucker_tensor_train.py::TestUniformGarbageAndDegenerate::test_d1_degenerates_to_vector`, `test_genuine_end_cores.py::TestUniformClosed` | shared backend |
| 11 | **Norms whose square is not representable**, in double and single precision, for `norm`, `inner`, `t3svd`, `base_point`, tangents | `test_uniform_tucker_tensor_train.py::...::test_t3svd_at_any_norm`, `test_genuine_end_cores.py::TestUniformClosed::test_norms_whose_square_is_not_representable`, `backend/test_edge_cases.py::TestNormsWhoseSquareIsNotRepresentable` (5), `::TestTangentsWhoseNormSquaredIsNotRepresentable` (4) | shared backend |
| 12 | **`rank_adjustment_sweep('left_to_right')`, `oversampled_ranks`, `unscale_modes`**: called by no new test | `test_uniform_tucker_tensor_train.py::...::test_rank_adjustment_sweep`, `test_boundary_arguments_ut3.py::TestTruncation::test_ranks_match_the_ragged_layer`, `test_packed_frontend.py::TestEveryUniformMethod::test_unscale_modes` | yes, 3 faults |
| 13 | **Default tolerances follow the precision** (`frame_allclose` and the other comparisons) | `test_equality_semantics.py::TestAllcloseOfFramesAndCoordinates` (3), `backend/test_edge_cases.py::TestTheFrontend::test_checkers_follow_the_precision` | yes |
| 14 | **A chain cut in two**: every operation done on the pieces and joined is the operation on the whole | `test_uniform_legs.py::TestCutting::test_what_keeps_the_tensor` (10 operations), `::TestTheChainOfATangent::test_cut_in_two` | not tried |
| 15 | **Two objects at two padded widths** through `project_ambient`, `transport`, `retract`; a right leg wider than the left padding | `test_two_paddings.py` (3), `test_uniform_manifold.py::TestKStackedTransportAndProjection::test_frames_and_tensors_padded_to_different_mode_widths`, `test_uniform_tangent_vectors.py::TestRetractAtWideLegs` | not tried |
| 16 | **Ranks and caps per stack element** in `t3svd` and the constructors; one number for all; a bad list; `use_jax=` | `test_uniform_tucker_tensor_train.py::...::test_t3svd_per_stack_max_ranks`, `::test_randn_per_stack_element_ranks` and three beside it, `test_dispatch.py::TestDispatch::test_jax_out_uniform_ctors` | yes, `use_jax` (no old test run) |

### Promises that are gone, which no port can restore as they are

The old test fails on the new code because the behaviour changed [run]. Each needs a decision.

| Old test | What it held | Now |
|---|---|---|
| `test_corewise_vectors.py::TestTheTypes::test_a_vector_of_other_masks_is_refused` | a core-space vector made at a point of other ranks is refused | accepted: the vector holds no masks |
| `test_properties.py::TestTheGeometriesRefuse::test_other_masks_are_another_frame_in_every_mode` | `MANIFOLD.inner` refuses vectors at frames with other masks in safe and unsafe mode | still refused in safe mode, because the frames differ; in unsafe mode it gives a number |
| `test_corewise_vectors.py::TestGroupsWithUnequalTuckerRanks` | shared `COREWISE.inner` and `.norm` refuse groups with unequal ranks | they compute; the other four members refuse |
| `test_dispatch.py::TestDispatch::test_jit_geometry_as_arg` | a geometry is an argument of a jitted function | `TypeError` from jax |
| `test_uniform_tangent_vectors.py::TestUT3FrameCheckers::test_consistency_residual_is_computed_once` | the residual is kept | computed at each call |

Small things met on the way: `x == y` on the new classes raises and says to use `a.allclose(b)`, a method the new classes do not have (it is `ut3.allclose`) [run]. `x + v` with a core-space vector no longer names `COREWISE.retract` (`TestNotATensor`, 14 cases).

## What the new tests establish

`test_ut3.py` (57 methods) and `test_ut3_manifold.py` (17), read in full; 23 s [run]. **On what they check, their inputs are harder than most of the old ones**: ground truth is a loop over the slots in use, masks are random with gaps, ranks vary over the stack, legs are wide, and every other slot holds junk of size 1e3. The old files mostly start from prefix masks. This is why 236 methods are covered outright. A port should keep these tests and add to them.

| Area | Functions | Inputs |
|---|---|---|
| T3 against dense | `to_dense`, `norm`, `sum`, `inner`, `apply_masks`, scaling, `direct_sum`, `direct_sum_stack(0)`, `reverse`, `segment`, `concatenate`, `widened`, `narrowed`, stack, unstack | stacks (), (2,), (2,3); junk, gaps, legs 2 and 1; a vector on the left leg only |
| T3 to T3 | `squash_tails` (left vector), four orthogonalizations, `t3svd` without caps, `rank_adjustment_sweep` in its default direction | the same; ranks compared with minimal ranks, not with the ragged result |
| `t3svd` with caps | tensor and TT singular values | one unstacked case, caps 2 and 2 |
| Ragged | `from_t3`, `to_t3`, and those of frames, points, vectors | T3 stacks (), (2,3); vectors C=(2,), K=(3,) and one gappy unstacked |
| Sampling | three kinds, tangents, transposes, Hessians, at a point and at a frame | W=(2,); C, K up to (2,3), (2,2); jets: values, and `apply` transpose at a frame; Hessians by difference quotient, no jets |
| Frames and points | `to_dense` with all 9 pairs of boundary arguments, `orthogonal_representations`, squashes, slot-moving methods, residuals, ranks and dimension against ragged | C, K; rL and rR of different widths and ranks; junk |
| Metric | gauge, dots, norms, `pair`, `allclose`, units | an orthonormal frame with random masks, C=(2,), K=(3,) |
| Geometries | all members of the four | mostly C=(2,), K=(3,); `retract` against `x + v` to second order and against ragged |
| Fits | trust-region Newton-CG and gradient descent, written in the test | four geometries, one small exact problem |
| jax | `norm`, `to_dense`, `t3svd`, `reverse`, one corewise transpose with `pair`, `tangent_to_dense`, `orthogonal_representations`, one product per geometry | single precision |
| Refusals | masks left out or of another shape, seams, sums at two frames, wrong classes, untied | one or two cases each |

Never varied: `d` (3 but for pieces), dtype in numpy, C with two axes in the geometries.

## The trial: one adapter, 29 old files

`trial/bundled.py` gives the pair (new arrays, new masks) the names and methods of the old classes; each method is one call of a new function. `MANIFOLD`, `COREWISE` and `shared` send a ragged call to the old geometry and a uniform one to the new. The test files are not edited: four import lines are rewritten by `sed` (`port.sh`); two files needed `dataclasses.replace` pointed at the adapter as well. The task asked for one file. The first passed so nearly whole that the others were cheap to add.

| File | Methods | Pass | Fail | Why the failures |
|---|---|---|---|---|
| `test_anchor_tangent_geometry.py` | 68 | 68 | 0 |  |
| `test_boundary_arguments_ut3.py` | 26 | 25 | 1 | weights |
| `test_boundary_rule_frames.py` | 34 | 30 | 4 | 2 fits, 1 `'open'` translated, 1 a wrong class gives `AttributeError` |
| `test_corewise_vectors.py` | 29 | 20 | 9 | 2 promises gone, 1 saving, 1 a fit, 2 what is refused when made, 3 words |
| `test_data_preparation.py` | 29 | 28 | 1 | words |
| `test_equality_semantics.py` | 16 | 14 | 2 | weights |
| `test_frame_edge_cases.py` | 15 | 10 | 5 | 3 augmented frames, 2 words |
| `test_frontend_sampling.py` | 12 | 10 | 2 | words |
| `test_genuine_end_cores.py` | 35 | 35 | 0 |  |
| `test_packed_frontend.py` | 38 | 28 | 10 | 8 fits, 2 words |
| `test_point_from_centers.py` | 15 | 15 | 0 |  |
| `test_sampling_boundary.py` | 18 | 16 | 2 | 1 words, 1 `docs/` not found |
| `test_sampling_messages.py` | 7 | 7 | 0 |  |
| `test_sampling_typed.py` | 19 | 18 | 1 | `docs/` not found |
| `test_scale_by_stack_of_numbers.py` | 6 | 5 | 1 | words |
| `test_sharing.py` | 84 | 70 | 14 | fits, models, weights; 3 of the adapter's ragged side |
| `test_two_paddings.py` | 4 | 4 | 0 |  |
| `test_uniform_base_point_cotangent.py` | 29 | 22 | 7 | 3 saving, 4 the layers mixed (words, and `zero_padding`) |
| `test_uniform_direct_sum.py` | 11 | 9 | 2 | words |
| `test_uniform_legs.py` | 45 | 40 | 5 | 4 fits, 1 words |
| `test_uniform_manifold.py` | 108 | 107 | 1 | `.data` |
| `test_uniform_probing.py` | 35 | 35 | 0 |  |
| `test_uniform_tangent_vectors.py` | 89 | 79 | 10 | 4 saving, 3 `repr`, 2 what is refused when made, 1 kept residual |
| `test_uniform_tucker_tensor_train.py` | 66 | 64 | 2 | words of one refusal; masks of floats accepted when made |
| `test_uniform_widths.py` | 15 | 14 | 1 | augmented frames |
| `backend/test_edge_cases.py` | 64 | 58 | 6 | 3 fits, 3 words |
| `test_uniform_chain_functions.py (4 methods)` | 4 | 3 | 1 | a generator read twice by the adapter |
| `test_properties.py (4 methods)` | 4 | 3 | 1 | promise gone |
| `test_dispatch.py (18 methods)` | 18 | 17 | 1 | promise gone: a geometry as an argument |
| **29 files** | **943** | **854** | **89** | |

"Fail" counts methods with at least one failing case. Sorted by cause, over all files:

| Cause | Where | To do |
|---|---|---|
| Fits, optimizers, weights and least-squares models take the old classes by `isinstance` | `test_sharing`, `test_packed_frontend`, `test_uniform_legs`, `test_boundary_rule_frames`, `test_equality_semantics`, `test_edge_cases` | wait |
| A refusal is there, with other words | nearly every file | a pattern per layer, or a pattern both meet |
| `save`, `load` of frames, points and vectors; augmented frames | `test_uniform_tangent_vectors`, `test_uniform_base_point_cotangent`, `test_corewise_vectors`, `test_frame_edge_cases`, `test_uniform_widths` | with the feature |
| About the bundle: masks refused when the object is made, `.data`, `repr`, kept residuals | `test_uniform_tangent_vectors`, `test_corewise_vectors`, `test_uniform_manifold` | old side only |
| A changed promise (table above) | four tests | decide |
| The adapter or the scratch location: a generator read twice, `'ones'` translated to `'open'`, `docs/` not beside the copy | 5 tests | not about the library |
| **A wrong number** | **none** | |

What the adapter hides, so that a pass is not read for more than it is:

- It compares masks itself in `+` and `allclose` of frames and tangents. With that switched off the three files that use it most gave the same results [run].
- It composes `stack`, `unstack`, `allclose` and the conversions of core-space vectors, which the new package lacks.
- It accepts `zero_padding=` and ignores it, and it carries the masks through `jit` as static data, which a user of the new package does by closing over them.
- Several passing methods in these files are ragged only, or go to the backend.

### The faults

| Fault in the copy | New tests | New doctests | Old test through the adapter |
|---|---|---|---|
| `minimal_ranks`, `has_minimal_ranks`, `frame_minimal_ranks`, `tangent_space_dimension` each ignores `sharing` (4) | not seen | not seen | seen |
| `rank_adjustment_sweep` ignores `sharing`; ignores `direction` (2) | not seen | not seen | seen |
| `oversampled_ranks` returns those of `p + 1` | not seen | not seen | seen |
| `t3svd` returns masks with every Tucker slot | **seen** | **seen** | seen |
| the four orthogonalizations do | not seen | not seen | seen |
| `entries` ignores `incoming_left`; `apply` ignores `incoming_right`; `apply_corewise_transpose` ignores both (3) | not seen | not seen | seen |
| `probe_corewise_transpose`, `apply_corewise_hessian` ignore `order` (2) | not seen | not seen | seen |
| `allclose` ignores its boundary arguments; `norm` its right one (2) | not seen | not seen | seen |
| `unscale_modes` returns `x` | not seen | not seen | seen |
| no check in `project_ambient`, `transport`, `retract`, shared `riesz`, shared `project_ambient` (5) | not seen | not seen | seen |
| `random_orthogonal_frame` ignores `use_jax` | not seen | not seen | not run |
| `frame_allclose` uses 1e-9 at any precision | not seen | not seen | seen |

## The plan for porting

| Step | What | Effort | Closes |
|---|---|---|---|
| 1 | Put the adapter in `tests/` (say `tests/_uniform_layer.py`) and run the ported files over both: a parameter `layer` in place of the import, old classes or adapter. The files are the same text, so nothing is weakened by hand | mechanical; the list of files below | gaps 1 to 16 but for part of 7 |
| 2 | In the files with their own refusal texts, one pattern per layer | small edits, about 25 methods | the refusals |
| 3 | A few direct tests in the new files, for what a new user writes: masks closed over in `jit`, two sets of masks through `transport`, the table of 29 broken conditions, exact masks after each function | about 150 lines, written new | 1, 2, 7 without the adapter between |
| 4 | When the old classes go: delete the old branch of the parameter. The adapter stays as a test helper, or the files are rewritten one by one | later | |

The alternative to step 1 is to change constructors and calls in each file (`x.norm()` to `ut3.norm(x, m)`): about 560 methods, by hand, each a chance to weaken a test. Its merit is that the tests would then read as the new package is used. The adapter is 341 lines that must be kept right; it contains no mathematics.

**Served by the adapter**: the 29 files of the table. **Not tried, expected to fit**: `test_boundary_arguments_t3`, `test_tucker_tensor_train_arguments`, `test_properties_of_*`, `test_jax_absent`. **Do not fit from outside the repository** and were not counted: `test_transposes_typed` and `test_laws_from_comments`, which look for modules and files by position. **Wait for fitting, weights or augmented frames**: `test_fitting`, `test_optimizers_frontend`, `test_plan`, `test_least_squares_oracle`, `test_oracle_data_space`, `test_uniform_weighted`, `test_aligned_augmented_frame_frontend`, `test_optimizer_results`, `test_corewise_value_and_gradient`.

**The backend's own tests** use the old class for one thing: `UniformTuckerTensorTrain.from_t3(x).data`, and `.to_dense()` or `.masks` to read a result. If the class goes they need a builder. `tests/_masking_caller.py` already has `uniform_t3(x.data, N=, n=, r=)`, `uniform_frame` and `dense_of`, which take and give raw data and name no class. So the change is mechanical.

## Doctests of the old modules

The old uniform docstrings have 61 examples (`tests_work/doct.txt`), the new package 23. Most of the 61 repeat what a test checks. These check something that the new tests and doctests do not:

| Old docstring | What it checks |
|---|---|
| `oversampled_ranks` | the numbers `[4, 5, 4] [1, 4, 4, 1]` |
| `rank_adjustment_sweep` | that the other direction keeps the tensor and leaves ranks that are not minimal |
| `pushforward_boundaries`, `to_ut3_boundaries` | the closing vectors written out, zeros in the other block |
| `unscale_modes` | the value, against ragged |
| `inner`, `norm` with `left_boundary='open'` | the value, against ragged |
| `randn` with ranks per stack element | the ranks and the padded widths |
| `direct_sum`, closed in one environment | `np.concatenate([a, a])` |
| `narrowed` after `t3svd` | lower ranks at the old widths, then cut |
| `augmented`, `at_augmented_frame`, `align_augmented` | wait |
| `ufv_aligned_augmented_frame` | the fixed point is the ragged one, at 300 passes. I found no test method of this on the frontend; `backend/test_uniform_augmented_frame.py::TestLoopAgainstRagged` looks like its backend counterpart (by name) |

## Per file

Counts of methods that reach an old class. C covered, W weaker, N not covered, B protects the backend (or the ragged half), F waits, X not applicable.

| File | Methods in file | Reach old | C | W | N | B | F | X |
|---|---|---|---|---|---|---|---|---|
| `backend/test_augmented_start.py` | 25 | 15 |  |  |  | 15 |  |  |
| `backend/test_curvature.py` | 74 | 1 |  |  |  | 1 |  |  |
| `backend/test_edge_cases.py` | 64 | 55 | 1 | 1 | 21 | 27 | 5 |  |
| `backend/test_frame_consistency.py` | 28 | 3 |  |  |  | 3 |  |  |
| `backend/test_geometry.py` | 30 | 14 |  |  |  | 14 |  |  |
| `backend/test_newton_system.py` | 5 | 5 |  |  |  | 5 |  |  |
| `backend/test_optimization_point_from_centers.py` | 2 | 2 |  |  |  | 2 |  |  |
| `backend/test_optimizer_display.py` | 43 | 1 |  |  |  | 1 |  |  |
| `backend/test_optimizers.py` | 81 | 8 |  |  |  | 8 |  |  |
| `backend/test_svd_and_conversion_returns.py` | 5 | 1 |  |  |  | 1 |  |  |
| `backend/test_t3_functions_returns.py` | 6 | 3 |  |  |  | 3 |  |  |
| `backend/test_tangent_functions_returns.py` | 4 | 1 |  |  |  | 1 |  |  |
| `backend/test_uniform_augmented_frame.py` | 41 | 9 |  |  |  | 9 |  |  |
| `backend/test_uniform_curvature.py` | 45 | 19 |  |  |  | 19 |  |  |
| `backend/test_uniform_fitting.py` | 22 | 19 |  |  |  | 19 |  |  |
| `backend/test_zero_reference.py` | 16 | 5 |  |  |  | 5 |  |  |
| `test_aligned_augmented_frame_frontend.py` | 12 | 11 |  |  |  |  | 11 |  |
| `test_anchor_tangent_geometry.py` | 68 | 59 | 25 | 2 | 1 | 31 |  |  |
| `test_block_sums.py` | 4 | 1 |  |  |  | 1 |  |  |
| `test_boundary_arguments_t3.py` | 27 | 1 |  |  | 1 |  |  |  |
| `test_boundary_arguments_ut3.py` | 26 | 26 | 5 | 6 | 11 | 4 |  |  |
| `test_boundary_rule_frames.py` | 34 | 33 | 7 | 2 | 7 | 15 | 2 |  |
| `test_corewise_value_and_gradient.py` | 10 | 1 |  |  |  |  | 1 |  |
| `test_corewise_vectors.py` | 29 | 21 | 5 | 6 | 8 |  | 1 | 1 |
| `test_data_preparation.py` | 29 | 6 |  |  | 2 | 4 |  |  |
| `test_dispatch.py` | 153 | 119 |  | 8 | 12 | 76 | 23 |  |
| `test_engine_data_space.py` | 18 | 2 |  |  |  | 2 |  |  |
| `test_equality_semantics.py` | 16 | 12 | 6 | 1 | 5 |  |  |  |
| `test_fitting.py` | 54 | 31 |  |  |  |  | 31 |  |
| `test_frame_edge_cases.py` | 15 | 15 | 1 | 3 | 3 | 4 | 4 |  |
| `test_frontend_sampling.py` | 12 | 12 | 1 | 2 | 3 | 6 |  |  |
| `test_genuine_end_cores.py` | 35 | 30 | 10 | 1 | 9 | 10 |  |  |
| `test_laws_from_comments.py` | 8 | 7 |  |  | 5 | 2 |  |  |
| `test_least_squares_oracle.py` | 18 | 4 |  |  |  |  | 4 |  |
| `test_optimizer_results.py` | 2 | 1 |  |  |  |  | 1 |  |
| `test_optimizers_frontend.py` | 61 | 29 |  |  |  |  | 29 |  |
| `test_oracle_data_space.py` | 11 | 4 |  |  |  |  | 4 |  |
| `test_packed_frontend.py` | 38 | 22 |  | 4 | 7 | 2 | 9 |  |
| `test_packing.py` | 39 | 1 |  |  |  | 1 |  |  |
| `test_plan.py` | 22 | 13 |  |  |  |  | 13 |  |
| `test_point_from_centers.py` | 15 | 1 |  |  |  | 1 |  |  |
| `test_properties.py` | 22 | 14 |  | 2 | 1 | 11 |  |  |
| `test_properties_of_frames_and_tangents.py` | 4 | 4 |  |  | 3 |  | 1 |  |
| `test_properties_of_returns.py` | 4 | 4 |  |  |  | 4 |  |  |
| `test_properties_of_uniform_returns.py` | 2 | 2 |  |  | 2 |  |  |  |
| `test_ragged_sequences.py` | 45 | 27 |  | 2 |  | 25 |  |  |
| `test_sampling_boundary.py` | 18 | 6 |  |  | 3 | 3 |  |  |
| `test_sampling_functions.py` | 22 | 3 |  |  |  | 3 |  |  |
| `test_sampling_messages.py` | 7 | 7 |  |  |  | 7 |  |  |
| `test_sampling_typed.py` | 19 | 2 |  |  | 2 |  |  |  |
| `test_sampling_uniform.py` | 23 | 1 |  |  |  | 1 |  |  |
| `test_scale_by_stack_of_numbers.py` | 6 | 6 | 2 |  | 1 | 3 |  |  |
| `test_sharing.py` | 84 | 32 | 1 | 3 | 10 | 11 | 7 |  |
| `test_transposes_typed.py` | 5 | 3 |  |  | 2 | 1 |  |  |
| `test_tucker_tensor_train.py` | 84 | 1 |  |  | 1 |  |  |  |
| `test_tucker_tensor_train_arguments.py` | 4 | 1 |  | 1 |  |  |  |  |
| `test_two_paddings.py` | 4 | 4 |  | 1 | 2 | 1 |  |  |
| `test_type_patterns_named.py` | 31 | 27 |  |  |  | 27 |  |  |
| `test_uniform_base_point_cotangent.py` | 29 | 29 | 14 | 10 | 4 |  |  | 1 |
| `test_uniform_chain_functions.py` | 54 | 4 | 3 |  | 1 |  |  |  |
| `test_uniform_direct_sum.py` | 11 | 11 | 2 | 5 | 3 | 1 |  |  |
| `test_uniform_legs.py` | 45 | 43 | 5 | 14 | 11 | 8 | 5 |  |
| `test_uniform_manifold.py` | 108 | 108 | 61 | 11 | 15 | 16 |  | 5 |
| `test_uniform_probing.py` | 35 | 35 | 13 | 11 | 8 |  |  | 3 |
| `test_uniform_tangent_vectors.py` | 89 | 87 | 51 | 12 | 18 | 1 |  | 5 |
| `test_uniform_tucker_tensor_train.py` | 66 | 65 | 23 | 17 | 20 | 4 |  | 1 |
| `test_uniform_weighted.py` | 37 | 34 |  |  | 1 |  | 33 |  |
| `test_uniform_widths.py` | 15 | 7 |  |  |  | 6 | 1 |  |
| `test_weighted.py` | 26 | 1 |  |  |  |  | 1 |  |
| **all** | | **1191** | **236** | **125** | **203** | **425** | **186** | **16** |

## Per test method

Methods without the prefix `test_`; the class before the colon. "How": F through the frontend class, B directly to the backend. For a covered group the new test is named; for the others, what is missing.

### backend/test_augmented_start.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (15) | TestFrameStructure: `accepts_the_frame_and_the_aligned_frame`, `ragged_rejections`, `uniform_rejections`; TestAugmentedStart: `a_start_of_x0_for_newton`, `zero_passes_is_the_hint_free_start`, `from_the_zero_tensor`, `a_stack_is_refused`; TestSeamNumerics: `probe_derivatives_uniform_against_ragged`, `shared_one_pass`, `exact_newton_from_a_augmented_start`, `zero_rank_old_points`; TestTheAugmentedFrameCenters: `consistent_and_reproducing_x0`, `garbage_in_the_old_point`, `the_uniform_helper_ignores_garbage_in_the_old_centers`, `the_uniform_helper_reads_real_slots_anywhere` | B. Input: `from_t3(x).data`, or none |

### backend/test_curvature.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (1) | TestRequiredSixthOperation: `every_layout_builds_an_exact_model` | B. Input: `from_t3(x).data`, or none |

### backend/test_edge_cases.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (1) | TestTheFrontend: `a_companion_is_of_this_geometry_and_this_point` | F. `test_ut3_manifold.TestSharedManifold.test_refusals` |
| weaker (1) | TestTheFrontend: `a_vector_times_an_array` | F. Missing: arrays as scalars for all classes |
| not covered (21) | TestT3s: `a_uniform_stack_has_one_shape`; TestLayerGaps: `uniform_operands_of_other_widths`, `uniform_direct_sum_stack_over_some_axes`, `sizes_count_the_real_entries`, `whole_tangents_between_the_layers`; TestPrecision: `single_precision_is_kept`; TestTheFrontend: `allclose_is_about_the_dense_tensors`, `checkers_follow_the_precision`, `small_refusals_and_one_mode`, `legs_of_other_lengths_across_a_stack_closed_with_ones`; TestNormsWhoseSquareIsNotRepresentable: `norm`, `difference_and_allclose`, `zero`, `inner`, `inner_of_a_tensor_with_itself_is_the_square`; TestTangentsWhoseNormSquaredIsNotRepresentable: `at_any_norm`, `the_residual_is_its_definition`, `zero`, `jit`; TestTangents: `one_tensor_projected_at_a_stack_of_frames`; TestSVDs: `caps` | F. They pass through the adapter [run], but for the text of one refusal |
| protects the backend (27) | TestT3s: `the_axes_of_a_sum`, `the_zero_tensor_is_rounded_to_rank_one`, `one_segment_given_as_lists`, `a_uniform_t3_times_a_traced_number`; TestRanksAndLegs: `the_zipper_boundary_with_a_matrix_for_each_frame`; TestSamplingData: `a_uniform_probe_with_an_open_right_leg_unpacked`, `a_uniform_frame_has_one_width_for_each_edge`; TestWideBoundaryLegs: `a_vector_for_each_sample_is_not_taken_for_one_for_each_element`, `the_ranks_to_grow_to_keep_the_tensor`; TestLayerGaps: `a_number_or_a_dense_tensor_on_the_left`; TestTheFrontend: `the_difference_of_two_forms_in_single_precision`, `the_gradient_of_a_difference_at_a_zero_core`, `allclose_of_two_forms_of_a_large_tensor`, `frames_equal_takes_frames`, `the_reference_refuses_what_does_not_fit`; TestNormsWhoseSquareIsNotRepresentable: `even_out`, `jax`; TestTangents: `the_pieces_of_a_uniform_tangent_fit_together`, `the_shared_retraction_on_raw_data`; TestSharedFactors: `a_companion_belongs_to_its_stack_of_frames`, `the_modes_of_a_group_have_one_rank`, `the_modes_of_a_group_have_their_slots_in_the_same_places`; TestSVDs: `factors_tied_to_rounding`, `real_slots_with_gaps`, `the_metric_and_the_pairing`, `tied_modes_with_slots_in_different_places`, `a_term_of_a_frame_with_edges_of_different_widths` | Many call the backend on raw data; the rest are ragged or read results through the class |
| waits (5) | TestSVDs: `the_exact_product_at_a_frame_with_other_paddings`, `the_model_of_a_stack_of_trial_vectors`, `the_refusals_of_a_fit`, `a_curvature_damping_for_each_element`, `a_fit_does_not_depend_on_where_the_real_slots_are` | Fits, optimizers, weights or augmented frames |

### backend/test_frame_consistency.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (3) | TestNoDenseTensor: `the_uniform_checkers`; TestUniformTwins: `a_library_built_uniform_frame_and_its_centers_pass`, `a_wrong_real_slot_fails_only_its_stack_element` | B. Input: `from_t3(x).data`, or none |

### backend/test_geometry.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (14) | TestGeometryValueIdentity: `uniform_geometry_same_rank_hits_different_rank_misses`, `uniform_sharing_is_part_of_the_identity`, `uniform_geometry_is_usable_as_a_cache_key`, `masks_compare_by_content_not_identity`; TestStackShape: `ragged_and_uniform_agree`; TestParametersMustBeFields: `cached_property_values_are_not_mistaken_for_parameters`; TestBasePointTangent: `uniform_coordinate_shapes_match_the_orthogonal_representation`, `asymmetric_tt_bonds`, `base_point_tangent_norm_equals_point_norm`; TestAuxKeyHygiene: `aux_masks_are_defensive_readonly_copies`; TestTheFrameReturnsTheCenters: `uniform_with_forced_padding`; TestPointNormSq: `against_dense`; TestTheCorewiseFrameIsThePoint: `uniform_against_ragged`, `a_frame_of_another_form_raises` | B. Input: `from_t3(x).data`, or none |

### backend/test_newton_system.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (5) | TestNewtonSystem: `gradient_and_gauss_newton_form_against_the_dense_jacobian`, `the_solver_solves_the_dense_newton_step`, `the_exact_form_is_the_lagrangian_hessian`, `the_iterates_are_those_of_the_sandwiched_cg`, `each_iteration_projects_the_direction_and_the_product` | B. Input: `from_t3(x).data`, or none |

### backend/test_optimization_point_from_centers.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (2) | TestJunkInTheEndCoresChangesNothing: `local_model_and_optimizers`; TestJunkInTheAugmentedStarts: `augmented_start_and_newton_from_it` | B. Input: `from_t3(x).data`, or none |

### backend/test_optimizer_display.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (1) | TestMakeNewtonDisplay: `uniform_equals_ragged` | B. Input: `from_t3(x).data`, or none |

### backend/test_optimizers.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (8) | TestBackendOptimizers: `uniform_point_norm_sq_garbage_robust`; TestProblemContracts: `regularized_objective_exact_at_a_raw_point`; TestOracleSeam: `the_acceptance_compares_like_with_like`, `a_query_given_the_models_held_runs_no_plain_sweep`, `point_data_reads_garbage_padding_as_nothing`; TestSwitchNewton: `threshold_disabled_is_gauss_newton`, `one_transpose_per_point`, `forced_at_zero_is_exact` | B. Input: `from_t3(x).data`, or none |

### backend/test_svd_and_conversion_returns.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (1) | TestWhatTheReturnsState: `the_frames_and_the_conversions` | B. Input: `from_t3(x).data`, or none |

### backend/test_t3_functions_returns.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (3) | TestStatedPropertiesOfReturns: `uniform`, `uniform_masks_alone`, `pieces_and_reversals_of_orthogonal_forms` | B. Input: `from_t3(x).data`, or none |

### backend/test_tangent_functions_returns.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (1) | TestStatedProperties: `projections_gauged_and_tied` | B. Input: `from_t3(x).data`, or none |

### backend/test_uniform_augmented_frame.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (9) | TestCompaction: `the_level_geometry`; TestLoopAgainstRagged: `cases`, `nothing_to_complete`, `zero_passes`, `a_stack_is_refused`; TestLoopSchedule: `the_schedule`, `the_stop_rule`, `structural_errors`; TestFrameWidths: `sweep` | B. Input: `from_t3(x).data`, or none |

### backend/test_uniform_curvature.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (19) | TestUniformInnerProductTwoHole: `per_element_vs_ragged`; TestUniformGeometryExactMembers: `the_frame_masks_at_tt_slack_through_the_model`, `d1_and_shared_and_corewise`; TestUniformExactLocalModel: `m27_the_exact_gradient_is_the_gauss_newton_gradient`, `problem_path_matches_the_ragged_problem_densely`, `flat_slots`; TestUniformExactNewton: `restart_backend_and_frontend`, `restart_backend_and_frontend_full_template`, `tucker_slack_start_backend_and_frontend`, `tt_slack_start_backend_and_frontend`, `tt_slack_start_backend_and_frontend_to_convergence`; TestUniformSharedExactModel: `the_frame_masks_at_tt_slack_through_the_model`, `padded_shared_restart`, `quadratic_form_is_the_second_derivative_along_the_shared_retraction`, `the_shared_retraction_is_second_order_here`, `m27_the_exact_gradient_is_the_gauss_newton_gradient`; TestUniformSharedExactNewton: `zero_padded_shared_restart`, `group_ceiling_restart_backend_and_frontend`, `group_ceiling_full_rank_start_is_the_ragged_run` | B. Input: `from_t3(x).data`, or none |

### backend/test_uniform_fitting.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (19) | TestUniformGeometryOps: `ops_match_frontend`, `masks_loop_invariant_across_points`; TestUniformSamplingTakesPackedVectors: `probe_takes_packed_vectors_and_agrees`, `apply_takes_packed_vectors`, `probe_derivatives_take_packed_vectors_and_agree`; TestUniformProblem: `plain_kinds_match_ragged`, `derivative_kinds_match_ragged`; TestUniformOptimizers: `gradient_descent_matches_ragged`, `newton_cg_matches_ragged`, `mc_sgd_matches_ragged_and_descends`, `adam_descends`; TestUniformMinimalRank: `nonminimal_x0_rejected`, `shared_minimality_is_the_shared_notion`, `a_local_model_at_a_nonminimal_point`, `uniform_minimal_reduces_same_tensor`, `uniform_minimal_noop_on_minimal`, `optimizer_runs_after_minimal`; TestSlackAugmentedStart: `optimizers_run_from_a_slack_padded_x0`, `a_start_wider_than_the_modes` | B. Input: `from_t3(x).data`, or none |

### backend/test_zero_reference.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (5) | TestZeroPointFrame: `uniform_twin_has_the_ragged_real_blocks`, `structural_errors`; TestReferenceResolution: `none_is_the_geometrys_own`; TestLayerIndependence: `reference_is_layer_independent`, `seeded_pairs_track` | B. Input: `from_t3(x).data`, or none |

### test_aligned_augmented_frame_frontend.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| waits (11) | TestTwinsAreTheirBackendCalls: `frame_padded`, `frame_padded_stack_and_sharing`, `loop_twins`, `align_augmented`, `at_augmented_frame`, `oversampled_ranks`, `augmented_start`; TestZeroOldPoint: `frame_twins`, `augmented_start`; TestValidation: `structural_messages`, `safe_mode_checks` | Fits, optimizers, weights or augmented frames |

### test_anchor_tangent_geometry.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (25) | TestUniformBoundaryOne: `orthogonal_representation`, `tangent_dense`, `shifted_tangent_dense`, `oblique_projection`, `orthogonal_projection`, `inner_product`, `probe`, `apply`, `entries`; TestUniformTails: `orthogonal_representation`, `tangent_dense`, `shifted_tangent_dense`, `oblique_projection`, `orthogonal_projection`, `inner_product`, `probe`, `apply`, `entries`; TestUniformTailedFrame: `orthogonal_representation`, `tangent_dense`, `shifted_tangent_dense`, `retraction`, `probe`, `apply`, `entries` | F. The same definitions in `TestTangents`, `TestMetric`, `TestSampling`, at `d` = 3; here `d` = 1, 2, 4 |
| weaker (2) | TestUniformBoundaryOne: `retraction`; TestUniformTails: `retraction` | F. Missing: `retract(0) = x`; the ranks of the result are the frame's |
| not covered (1) | TestOnceWrongAnswers: `uniform_doubled_rank_tangent_at_d1` | F |
| protects the backend (31) | TestRaggedBoundaryOne: `orthogonal_representation`, `tangent_dense`, `shifted_tangent_dense`, `oblique_projection`, `orthogonal_projection`, `inner_product`, `retraction`, `lift`, `probe`, `apply`, `entries`; TestRaggedTails: `orthogonal_representation`, `tangent_dense`, `shifted_tangent_dense`, `oblique_projection`, `orthogonal_projection`, `inner_product`, `retraction`, `lift`, `probe`, `apply`, `entries`; TestRaggedTailedFrame: `orthogonal_representation`, `tangent_dense`, `shifted_tangent_dense`, `retraction`, `probe`, `apply`, `entries`; TestUniformBoundaryOne: `lift`; TestUniformTails: `lift` | The ragged half, and the lift (backend) |

### test_block_sums.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (1) | TestAgainstDenseSums: `engine_and_oracle` | B. Input: `from_t3(x).data`, or none |

### test_boundary_arguments_t3.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| not covered (1) | TestInnerAndNorm: `a_matrix_stands_between_two_legs_of_any_sizes` | F |

### test_boundary_arguments_ut3.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (5) | TestWrongAnswers: `norm_with_a_left_boundary_rank_above_one`; TestDenseAndSquash: `the_uniform_layer_keeps_wide_legs`; TestSegments: `segment_then_concatenate_is_the_identity`, `a_segment_is_the_ragged_segment`; TestSamplingOnGappyLegs: `entries_apply_probe` | F. `TestAgainstDense`, `TestSampling.test_values` |
| weaker (6) | TestDenseAndSquash: `to_dense_closes_and_opens_each_leg`, `one_vector_for_the_whole_stack`, `squash_contracts_the_vectors_and_leaves_one_real_slot`; TestTruncation: `t3svd_and_rank_adjustment_keep_open_legs`, `shared_factors_with_different_arguments_on_the_two_sides`; TestHandBuiltMasks: `every_family_against_dense` | F. Missing: right vectors and open legs for the plain T3 (new: left vector); tied factors with different arguments at the two ends |
| not covered (11) | TestInnerAndNorm: `inner_and_norm_against_dense`, `open_legs_pair_slot_with_slot`; TestTruncation: `ranks_match_the_ragged_layer`; TestOrthogonalityClaims: `t3svd_assume_orthogonal_with_a_wide_right_leg`, `uniform_rank_adjustment_with_a_wide_leg_keeps_the_tensor`, `orthogonal_representations_already_left_orthogonal_with_a_wide_left_leg`; TestSegments: `a_join_of_pieces_of_different_padded_widths`, `the_raises`; TestRaises: `structural_errors`, `the_boundary_arguments_come_first`, `legs_of_different_sizes_across_a_stack` | F |
| protects the backend (4) | TestWrongAnswers: `orthogonalization_keeps_end_masks_with_gaps`; TestCorewiseTransposeAndHessian: `against_the_ragged_layer`; TestHandBuiltMasks: `corewise_transpose_against_the_ragged_layer`; TestSweepCarriesItsBoundary: `from_sweep_takes_the_ragged_signature_and_reads_the_sweeps_boundary` | B. Input: `from_t3(x).data`, or none |

### test_boundary_rule_frames.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (7) | TestUniformRule: `the_members_with_the_legs_open_against_dense`, `project_tied_with_the_legs_open_against_dense`, `the_frame_rank_methods_agree_with_the_ragged_frame`; TestUniformSquash: `the_closed_tensors_do_not_change`, `a_squashed_base_point_is_the_closed_point`; TestUniformCutJoin: `cut_then_join_is_the_identity`, `the_pieces_reassemble_the_tangent_by_the_block_chain` | F. `TestMetric`, `TestTangents.test_other_forms`, `.test_the_methods_that_move_slots`, `.test_a_piece_fits_its_neighbour`; `test_ut3_manifold` |
| weaker (2) | TestUniformRule: `the_boundary_arguments_of_a_projection_are_for_a_dense_tensor`, `stacks_C_and_K` | F. Missing: with C and K against an explicit projector; what is refused as a boundary argument |
| not covered (7) | TestJoinTakesOneLayer: `a_piece_of_the_other_layer_raises`; TestUniformSquash: `the_two_lines_that_close_a_point`, `a_vector_per_frame_closes_a_stack_of_tangents`; TestUniformCutJoin: `a_piece_of_an_orthonormal_frame_is_orthonormal`, `pieces_gauged_separately_join_into_a_vector_not_gauged`, `base_points_made_separately_join_into_centers_of_no_point`, `pieces_of_different_padded_widths_join` | F |
| protects the backend (15) | TestRaggedRule: `the_members_with_the_legs_open_against_dense`, `project_tied_with_the_legs_open_against_dense`, `the_boundary_arguments_of_a_projection_are_for_a_dense_tensor`, `stacks_C_and_K`, `two_operands_need_legs_of_the_same_size`, `the_frame_rank_methods_against_the_jacobian`; TestRaggedSquash: `the_closed_tensors_do_not_change`, `a_squashed_base_point_is_the_closed_point`, `the_two_lines_that_close_a_point`, `a_vector_per_frame_closes_a_stack_of_tangents`; TestRaggedCutJoin: `cut_then_join_is_the_identity`, `a_piece_of_an_orthonormal_frame_is_orthonormal`, `the_pieces_reassemble_the_tangent_by_the_block_chain`, `pieces_gauged_separately_join_into_a_vector_not_gauged`, `base_points_made_separately_join_into_centers_of_no_point` | The ragged half |
| waits (2) | TestTheOptimizersRefuseWideLegs: `a_wide_start_is_refused`, `a_given_start_base_point_with_a_wide_leg_raises` | Fits, optimizers, weights or augmented frames |

### test_corewise_value_and_gradient.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| waits (1) | TestValueAndGradient: `uniform_agrees_with_ragged` | Fits, optimizers, weights or augmented frames |

### test_corewise_vectors.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (5) | TestPushforward: `uniform_with_junk_in_the_padding`; TestTheTransposes: `pair_is_the_sample_of_the_pushforward`; TestTheGeometry: `uniform_inner_and_norm_read_the_real_entries`, `uniform_riesz_keeps_the_padding`, `randn` | F. `TestSampling.test_derivatives`, `.test_transposes`; `TestCorewiseVectors.test_the_metric`; `test_ut3_manifold.TestCorewise` |
| weaker (6) | TestTheGeometry: `the_tied_precondition`; TestTheTypes: `vectors_and_covectors`, `manifold_and_corewise_objects_are_not_mixed`, `one_layer_per_call`; TestBetweenTheLayers: `the_round_trips_and_the_tensor`, `the_wrong_point_or_type_raises` | F. Missing: unsafe mode returns the tied point nearest `x + v`; a gappy point with K and `d` = 1, 2, 4 in the conversions, and the way back; covector for vector and the layers mixed, member by member |
| not covered (8) | TestTheGeometry: `shared_riesz_is_the_group_mean`; TestTheTypes: `a_vector_of_other_masks_is_refused`; TestTheClasses: `stack_unstack`, `save_load`, `construction_is_checked`; TestNotATensor: `both_layers_both_orders`; TestGroupsWithUnequalTuckerRanks: `every_member_raises`; TestTheUniformClassesParseTheirParts: `a_misfit_is_refused` | F. `stack`, `unstack`, `save`, `load` do not exist yet; two refusals are gone |
| waits (1) | TestTheSharedStart: `an_untied_start_is_tied_on_both_layers` | Fits, optimizers, weights or augmented frames |
| not applicable (1) | TestTheUniformClassesParseTheirParts: `masks_over_more_of_the_stack` | About the bundle, or an option that is gone |

### test_data_preparation.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| not covered (2) | TestRescaleCoordinates: `the_methods_raise_on_scales_of_the_wrong_form`; TestUniformUnscaleCoordinates: `the_method_equals_the_function_and_the_ragged_method` | F |
| protects the backend (4) | TestUniformUnscaleCoordinates: `the_corruption_helper_reaches_only_the_padding`, `equal_to_ragged_on_real_parts_with_garbage_in_the_padding`, `packed_scales_are_the_ragged_ones`; TestTheRaggedOnlyHelpers: `every_refusal_with_its_words_and_its_fix` | B. Input: `from_t3(x).data`, or none |

### test_dispatch.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| weaker (8) | TestDispatch: `jit_corewise_vectors_and_geometry`, `jit_uniform`, `jit_uniform_geometry`, `jit_uniform_probing`, `jit_uniform_corewise_transpose`, `jit_coordinate_linear_algebra`; TestTracedMaskGuard: `traced_masks_rejected_everywhere`, `the_right_form_works` | F. Missing: see gap 7 |
| not covered (12) | TestDispatch: `jit_uniform_sums_and_weights`, `jit_boundary_arguments`, `jit_the_corewise_conversions`, `the_sampling_methods_take_compiled`, `jit_geometry_as_arg`, `jit_uniform_boundary_arguments`, `jit_cross_layer_fv_converters`, `jit_uniform_derivatives`, `stack_unstack_keeps_masks_host`, `mask_rebuild_does_not_recompile`, `jax_out_uniform_ctors`; TestJitUniformWeighted: `jit_svd_gauge_representations` | F |
| protects the backend (76) | TestDispatch: `jit_pad_safe_svd`, `pinned_primitives_dispatch`, `jit_tucker_tensor_train`, `jit_tangent`, `jit_the_interpreter_on_multi_group_strings`, `jit_the_first_pair`, `jit_jet_contract`, `jet_contract_scan_is_one_lax_scan`, `jit_jets_and_data_preparation`, `jit_the_three_data_metrics`, `jit_ut3_functions_of_the_chain`, `jit_ut3_unscale_modes`, `one_dispatch_over_all_the_inputs_of_a_call`, `the_block_weight_at_no_jets_is_a_new_floating_jax_array`, `a_numpy_float64_array_with_a_jax_array_when_x64_is_off`, `jit_the_kind_first_preparation_functions`, `the_kind_first_probe_functions_refuse_a_packed_array_while_tracing`, `one_dispatch_over_all_the_inputs_of_a_kind_first_call`, `the_rescale_modes_refuse_wrong_scales_under_jit`, `the_checkers_run_under_jit`, `packing_runs_under_jit`, `jit_the_least_squares_oracle`, `jit_the_sampling_functions`, `jit_sampling_variables`, `jit_sampling_variables_with_a_stack_of_directions`, `jit_sampling_variables_curvature_and_the_corewise_point`, `jit_sampling_variables_the_apply_kind`, `jit_sampling_variables_the_entries_kind`, `jit_sampling_variables_on_the_uniform_layout`, `jit_sampling_with_boundary_data`, `an_eager_uniform_call_twice_compiles_nothing_the_second_time`, `sampling_variables_in_sequence`, `sampling_variables_first_pairs`, `sampling_variables_over_orders`, `sampling_variables_sites_at_once`, `an_eager_call_with_sites_at_once_twice_traces_nothing_the_second_time`, `an_entries_index_out_of_range_in_sequence`, `a_call_on_jax_has_numpys_values`, `the_gradient_of_the_objective_through_the_engine`, `an_eager_call_twice_traces_nothing_the_second_time`, `an_eager_call_in_sequence_makes_its_outputs_once`, `jit_dense_sampling_functions`, `jit_input_jet_helpers`, `jit_backend`, `jit_curvature_lift`, `jit_inner_product_two_hole`, `jit_plain_kind_two_holes`, `jit_derivative_kind_two_holes`, `jit_uniform_exact_ops`, `cg_tolerance_is_not_stale`, `cg_solve_under_jit`, `cg_radius_is_not_stale`, `inputs_moved_for_jit`, `exact_newton_cg_jit_compiles_the_cg_once_and_floors_at_float32`, `jit_ragged_local_model_parameterized_kind`, `jit_the_outgoing_messages`, `jit_the_incoming_messages`, `dynamic_shape_dispatch`, `zero_point_frame_dispatch`, `empty_frame_dispatch`, `augmented_frame_dispatch`, `align_augmented_frame_dispatch`, `aligned_augmented_frame_dispatch`, `tree_block_until_ready_dispatch`, `pad_safe_pinned_completion_dispatch`, `frame_widths_dispatch`, `uniform_empty_frame_dispatch`, `uniform_augmented_frame_dispatch`, `uniform_align_augmented_frame_dispatch`, `compact_frame_dispatch`, `uniform_aligned_augmented_frame_dispatch`, `jax_matches_numpy_smoke`; TestJetDtypeUnderX64: `float32_in_float32_out`; TestJitUniformWeighted: `jit_uniform_frame_helpers`; TestCurvatureJvpOracle: `uniform_probe_two_hole_at_jets_is_the_jvp_of_its_transpose`; TestTheProgramIsTheSameInD: `the_counts_are_the_same_at_d_3_and_5` | Backend, engine or ragged; most reach the old class only through `setUp` |
| waits (23) | TestDispatch: `jit_shared_geometry_fitting`, `jit_fitting`, `jit_optimizer_wholestep`, `jit_uniform_optimizer_wholestep`, `jit_uniform_local_model`, `local_model_rebuilt_each_step_is_one_jit_cache_key`, `jit_exact_local_model`, `exact_local_model_rebuilt_each_step_is_one_jit_cache_key`, `jit_exact_frontend_local_model`, `jit_shared_exact_local_model`, `jit_uniform_exact_local_model_is_one_cache_key`, `uniform_exact_newton_cg_use_jit`, `jit_shared_uniform_exact`, `frontend_exact_newton_cg_use_jit`, `jit_shared_uniform_local_model`, `jit_uniform_weighted_gn_model`; TestUniformAlignedLoopJit: `eager_equals_jit`, `compile_count`, `eager_jax_compiles_nothing_twice`; TestAlignedAugmentedFrameFrontend: `twins`, `augmented_start_and_newton_cg`; TestJitUniformWeighted: `jit_uniform_tensor_weights`, `jit_uniform_tangent_metric` | Fits, optimizers, weights or augmented frames |

### test_engine_data_space.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (2) | TestTheCheck: `a_packed_object_has_the_edge_N`; TestAHeldSeedIsNotWeighted: `w_tilde_and_a_second_order_c_never_carry_K` | B. Input: `from_t3(x).data`, or none |

### test_equality_semantics.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (6) | TestNamedEqualityChecks: `train_tensor_equality_is_gauge_and_padding_invariant`, `frame_equality_is_the_same_tangent_space_question`; TestUniformEqualityReadsTheRealSlots: `corewise_equal_ignores_the_padding`, `frame_and_coordinates_ignore_the_padding`, `masked_allclose_ignores_the_padding`, `tangent_reductions_ignore_the_padding` | F. `TestAgainstDense.test_allclose`, `TestFramesAndPoints.test_frames_compared_at_the_slots_in_use`, `TestMetric.test_closeness` |
| weaker (1) | TestNamedEqualityChecks: `tangent_weights_coordinates_checks` | F |
| not covered (5) | TestExplicitEqOperator: `eq_raises_hash_raises_identity_holds`; TestUniformEqualityReadsTheRealSlots: `a_different_width_is_still_unequal`; TestAllcloseOfFramesAndCoordinates: `the_reference_is_symmetric`, `the_default_rtol_follows_the_precision`, `a_stack_mismatch_raises` | F. Its list of classes has no new class; `==` and `hash` do raise [run] |

### test_fitting.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| waits (31) | TestLocalModel: `dense_truth`, `uniform_regularizer`, `razor_self_containment`, `jacobian_and_gn_quadratic`, `derivative_models`; TestUniformLayerLocalModel: `matches_backend_local_model`, `gauged_gradient_and_self_consistency`, `every_geometry_serves_both_layers`, `same_frame_guard`; TestTheUniformSameFrameGuard: `a_frame_differing_only_in_its_padding_is_the_model_s_frame`, `a_frame_differing_only_in_its_padding_under_jit`, `a_frame_moved_on_a_real_slot_is_refused_in_safe_mode_only`, `a_frame_of_other_rank_masks_is_refused_in_every_mode`, `a_frame_of_other_rank_masks_is_refused_under_jit`, `a_frame_padded_wider_is_refused_in_every_mode`, `a_frame_of_other_mode_sizes_is_refused_in_every_mode`; TestTheCallersFrameIsCarried: `the_model_and_its_tangents_are_at_the_callers_frame`, `values_bitwise_those_of_a_derived_frame`, `no_frame_given_the_frame_is_derived`, `rebuilt_from_its_pytree_the_frame_is_derived`; TestUniformBackendGeometryFromFrame: `from_frame_is_from_point_without_the_orthogonalization`, `gauss_newton_regularized_numbers_unchanged`; TestExactLocalModel: `matches_the_backend_exact_local_model`, `uniform_matches_the_backend_exact_local_model`, `shared_uniform_matches_the_backend_exact_local_model`, `retract_is_the_geometrys_and_the_backend_models`, `shared_corewise_matches_the_backend`, `plain_kinds_match_the_backend_exact_local_model`, `derivative_kinds_match_the_backend_exact_local_model`, `every_kind_builds_exact`, `shared_manifold_matches_the_backend` | Fits, optimizers, weights or augmented frames |

### test_frame_edge_cases.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (1) | TestStacksAndIndices: `a_stack_has_one_shape` | F. `TestTangents.test_what_a_stack_and_a_join_refuse` |
| weaker (3) | TestStacksAndIndices: `base_points_are_stacked_and_nothing_else`, `a_vector_is_scaled_by_a_scalar`, `a_unit_has_one_entry` | F. Missing: an array of size 1 as a scalar; part of an index in `tangent_unit`; stacking tangents as points |
| not covered (3) | TestOpenLegs: `centers_are_compared_with_the_legs_open`, `random_orthogonal_keeps_the_legs_it_was_asked_for`; TestStacksAndIndices: `the_sum_over_the_tangents_stack` | F |
| protects the backend (4) | TestStacksAndIndices: `the_pieces_of_a_uniform_frame_are_frames`; TestAPointAtHigherRanks: `it_is_the_point_at_its_own_frame`, `the_whole_alignment_takes_a_frame_of_any_ranks`, `lower_ranks_are_refused` | B. Input: `from_t3(x).data`, or none |
| waits (4) | TestOpenLegs: `a_padded_point_is_squashed_by_its_user`; TestStacksAndIndices: `weights_have_one_stack`; TestAPointAtHigherRanks: `a_step_given_the_points_own_ranks_is_right`, `ranks_that_no_manifold_has_are_lowered_with_a_warning` | Fits, optimizers, weights or augmented frames |

### test_frontend_sampling.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (1) | TestTheSumFlag: `unsummed_sums_to_the_default` | F |
| weaker (2) | TestEachMethodIsItsBackendFunction: `the_uniform_classes`; TestTheChecks: `a_direction_is_a_corewise_tangent_of_the_layer` | F. Missing: `corewise_tangent` with jets; a direction of the wrong kind in the sampling methods |
| not covered (3) | TestTheChecks: `a_malformed_sample_raises`, `an_integer_order_raises_a_type_error`, `entries_takes_no_order_and_refuses_a_nested_list` | F |
| protects the backend (6) | TestEachMethodIsItsBackendFunction: `the_tensor_train`, `the_tangent`; TestTheCorewiseHessianMethods: `symmetric`, `the_derivative_of_the_transpose_by_an_exact_polynomial_fit`; TestTheDerivativeConversion: `against_an_exact_polynomial_derivative`; TestNoSymmetricProblem: `swapping_the_sample_and_the_residual_changes_the_result` | Ragged only |

### test_genuine_end_cores.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (10) | TestUniformClosed: `every_core_is_orthonormal_and_every_center_is_the_point`, `junk_in_the_frame_padding_changes_no_verdict`; TestUniformOpen: `every_core_is_orthonormal_and_the_point_is_the_open_tensor`, `tangents_their_metric_and_the_sampling_maps`, `the_tangents_of_a_uniform_open_frame`, `gappy_boundary_masks`; TestOneRealSlotNotFirst: `the_end_cores_are_orthonormal_and_the_point_is_x`; TestOpenFramesUnderTheBoundaryRule: `project_ambient_and_transport`, `the_rank_methods_count_the_legs`; TestJit: `uniform_jit_equals_eager` | F. `TestTangents.test_orthogonal_representations`, `TestFramesAndPoints.test_a_point`, `TestJax.test_jit_of_a_tangent` |
| weaker (1) | TestT3svdOrthogonalRepresentations: `closed_and_open` | F. Missing: orthonormal cores checked for the frame of a truncation, with legs open and closed |
| not covered (9) | TestUniformClosed: `norms_whose_square_is_not_representable`, `the_two_chains_closed_are_x_over_its_norm`, `x_and_minus_x_differ_in_the_sign_of_the_end_cores`, `the_zero_tensor_has_unit_end_cores`, `a_stack_mixing_a_zero_and_a_nonzero_point`, `a_rank_deficient_and_a_non_minimal_point`; TestUniformOpen: `a_far_size_shrinks`; TestOpenFramesUnderTheBoundaryRule: `the_rank_methods_read_the_tensor_ranks_at_boundary_size_one`, `random_orthogonal_like_keeps_the_legs` | F |
| protects the backend (10) | TestRaggedClosed: `every_core_is_orthonormal_and_every_center_is_the_point`, `norms_whose_square_is_not_representable`, `the_two_chains_closed_are_x_over_its_norm`, `x_and_minus_x_differ_in_the_sign_of_the_end_cores`, `the_zero_tensor_has_unit_end_cores`, `a_stack_mixing_a_zero_and_a_nonzero_point`, `a_rank_deficient_and_a_non_minimal_point`; TestRaggedOpen: `every_core_is_orthonormal_and_the_point_is_the_open_tensor`, `a_far_size_shrinks`, `tangents_their_metric_and_the_sampling_maps` | The ragged half |

### test_laws_from_comments.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| not covered (5) | TestTheLawsFromTheComments: `the_input_law_on_the_42_transposes`, `the_jet_law_on_the_24_transposes_with_jets`, `the_input_law_on_the_36_forwards_and_tangents`, `the_jet_law_on_the_24_forwards_and_tangents_with_jets`; TestAWrongSpaceFails: `each_fails` | Read from the signatures of the old methods; the new signatures state the same types |
| protects the backend (2) | TestWhatTheCommentsDoNotSay: `the_78_are_the_hand_written_78`, `the_census_and_every_row_is_needed` | B. Input: `from_t3(x).data`, or none |

### test_least_squares_oracle.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| waits (4) | TestTheEngineAdditions: `computed_names_is_what_the_engine_runs`, `frame_shape`, `frame_form`; TestQuery: `the_uniform_layout_after_pack_batch` | Fits, optimizers, weights or augmented frames |

### test_optimizer_results.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| waits (1) | TestOptimizerResults: `ranks_legs_masks_and_ties` | Fits, optimizers, weights or augmented frames |

### test_optimizers_frontend.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| waits (29) | TestFrontendUniformOptimizers: `gradient_descent_matches_ragged`, `newton_cg_recovers`, `per_mode_weight_recovers`, `verbose_display_matches_ragged`, `regularizer_matches_ragged_and_garbage_robust`, `mc_sgd_and_adam_adapters`, `every_geometry_serves_both_layers`, `nonminimal_x0_handled_transparently`; TestTheStart: `shared_manifold_from_an_untied_start`, `corewise_from_a_non_minimal_start`; TestFrontendHeadsAndKeywords: `newton_cg_timing_runs`; TestFrontendExactNewton: `frontend_is_the_backend_run_bitwise`, `options_with_no_effect_and_unbuilt_geometries_raise`, `zero_padded_shared_restart_through_the_frontend`, `zero_padded_shared_restart_through_the_uniform_frontend`; TestFrontendExactNewtonPlainKinds: `probe`, `apply`, `entries`; TestFrontendExactNewtonDerivativeKinds: `apply_derivatives`, `entries_derivatives`; TestFrontendSwitchNewton: `a_switch_run_is_the_backend_run`; TestReview4aChecks: `frame_on_a_corewise_geometry_raises_structurally`, `a_shared_geometrys_given_frame_must_be_tied`, `the_batch_is_checked_where_it_enters`, `shared_retract_reuses_the_builds_companion`; TestTheRelativeStep: `on_the_manifold`, `on_the_cores`; TestOneKindAndOrderPerFit: `a_drawn_batch_of_another_kind_or_order`; TestNewtonTailsRegularizedAndShared: `regularized_and_shared_fits_converge` | Fits, optimizers, weights or augmented frames |

### test_oracle_data_space.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| waits (4) | TestPacking: `garbage_in_the_packed_padding_changes_nothing`; TestFResolution: `against_a_dense_sum_over_zs_shape`; TestTheDataSums: `a_batch_that_would_be_miscounted_cannot_be_made`; TestStackedDataAreSeparateFits: `each_element_is_its_own_fit` | Fits, optimizers, weights or augmented frames |

### test_packed_frontend.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| weaker (4) | TestEveryUniformMethod: `ut3_methods`, `ut3tangent_methods`, `entries_methods`; TestTheRefusals: `U1_to_U3` | F. Missing: tangents, transposes and Hessians with orders (1,), (2,), (1, 1) and jets of other sizes by mode; W = () and (2, 3); a table of 16 calls refusing a tuple, a list, a bare array (new: one call) |
| not covered (7) | TestEveryUniformMethod: `unscale_modes`, `mode_sizes_and_width_compared`; TestTheCustomLossWalk: `the_walk`; TestTheRefusals: `U7`, `I1_to_I3_and_a_bool_array`, `the_order_of_the_checks`, `the_hessians_read_c_and_the_directions` | F |
| protects the backend (2) | TestPackedVectors: `jax`; TestARaggedMethodGivenAPackedVectors: `a_packed_vectors_one_bare_array_and_a_dict_are_refused` | B. Input: `from_t3(x).data`, or none |
| waits (9) | TestTheFrontendBatch: `where_it_enters_packed`, `pytree`; TestWhereABatchEnters: `a_batch_of_another_type_is_refused`, `the_rows`; TestTheLocalModel: `a_uniform_probe_model`, `apply_and_entries_models_return_arrays`; TestAUniformFitNamesNoBackendModule: `probe_and_entries`; TestAdamOnAUniformManifold: `adam_on_a_manifold_geometry_runs_and_descends`; TestAFitAtAPaddedWidth: `the_fit_at_a_padded_width_is_the_fit_on_the_real_modes` | Fits, optimizers, weights or augmented frames |

### test_packing.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (1) | TestFrameStackShape: `the_four_forms` | B. Input: `from_t3(x).data`, or none |

### test_plan.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| waits (13) | TestEveryQueryRunsUnderThePlan: `every_query`, `no_plan_is_the_default_plan`; TestWhatAModelHolds: `the_values`, `the_default`, `an_exact_product_runs_only_what_depends_on_the_direction`, `a_gauss_newton_product_recomputes_nothing`; TestAllSettingsTogether: `newton`; TestChunked: `the_samples_and_the_weights`, `a_batch_with_no_zero_sample`, `packing_and_chunking_commute`, `a_batch_with_no_data`; TestTheFitOnTheChunkedBatch: `the_model`, `newton_steps` | Fits, optimizers, weights or augmented frames |

### test_point_from_centers.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (1) | TestThePointPlusAStackOfTangents: `k_equals_d` | B. Input: `from_t3(x).data`, or none |

### test_properties.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| weaker (2) | TestTheGeometriesRefuse: `each_broken_condition_is_refused_in_safe_mode_only`, `what_needs_no_condition_is_accepted` | F. Missing: about 21 of the 29 conditions, and that unsafe mode accepts each; what needs no condition is accepted |
| not covered (1) | TestTheGeometriesRefuse: `other_masks_are_another_frame_in_every_mode` | F |
| protects the backend (11) | TestTheLanguage: `what_is_read`, `the_matcher_reads_what_it_would_without_them`; TestWhatShapesAndMasksDecide: `minimal_ranks_are_those_of_the_rank_functions`, `squashed`, `prefix_masks`, `prefix_masks_leave_the_legs_out`, `a_property_is_about_the_slots_that_real_names`, `the_letters_of_another_frame`; TestTheChecker: `masks_in_another_argument`, `a_refusal_names_the_function_and_the_arguments`, `under_jit_the_numbers_are_not_checked` | `match_types` and the checker, which the new package also uses; they name old classes in their annotations |

### test_properties_of_frames_and_tangents.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| not covered (3) | TestTheReturns: `frames`, `base_points`, `tangents` | F |
| waits (1) | TestTheReturns: `augmented_frames` | Fits, optimizers, weights or augmented frames |

### test_properties_of_returns.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (4) | TestTheDefinitions: `each_is_false_of_something`; TestTheReturns: `the_methods_of_a_t3`, `frames_and_tangents`, `shared` | B. Input: `from_t3(x).data`, or none |

### test_properties_of_uniform_returns.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| not covered (2) | TestTheReturns: `a_t3_and_its_weights`, `the_geometries` | F |

### test_ragged_sequences.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| weaker (2) | TestTheUniformLayer: `the_frontend_takes_one_array`, `a_dtype_that_is_not_an_integer_one_is_refused` | F. Missing: an index as a tuple, of floats, of booleans, in the new `entries` |
| protects the backend (25) | TestRaggedFacesRefuseAUniformObject: `each_refuses_a_uniform_object`; TestAnEntriesFitInEveryFormOfIndex: `entries`; TestTheUniformBackend: `E1_the_input_jets`, `E2_the_entries_index`, `E3_E4_the_data_and_the_full_weight`, `E5_a_held_variable_of_the_type_of_z`, `E6_E7_a_held_variable_due_as_one_array`, `E8_E9_E10_the_directions_and_Vc`, `E8_E9_the_fix_names_the_frame_s_widths`, `E11_E12_E13_the_supercores_whole`, `E14_a_packed_sample_of_too_few_axes`, `T1_each_twin_refuses_a_ragged_point_or_frame`, `E1_E2_each_twin_refuses_a_ragged_sample`, `the_twins_give_the_ragged_values_on_packed_input`, `S1_S2_S3_ut3_unscale_modes`, `S4_S5_the_two_supercores`, `E1_E5_a_PackedVectors_through_the_twins`, `a_number_as_the_sample_or_a_held_Jp`, `F1_to_F4_a_store_in_the_other_layout_s_form`, `F1_a_jax_array_or_a_tracer_as_a_store_is_one_array`, `each_twin_refuses_each_of_its_per_mode_arguments`, `B1_B2_pack_batch`, `O1_O2_W1_the_oracle_and_the_batch`, `F1_frame_padded_width`, `the_deleted_names_are_gone` | B. Input: `from_t3(x).data`, or none |

### test_sampling_boundary.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| not covered (3) | TestValues: `the_uniform_tensor`; TestTransposes: `the_uniform_transposes`; TestRaises: `a_wrong_vector_or_string` | F |
| protects the backend (3) | TestValues: `tangents_at_frames_of_open_tensors`; TestTransposes: `the_blocks_per_sample`; TestAcrossACut: `on_the_uniform_layer` | B. Input: `from_t3(x).data`, or none |

### test_sampling_functions.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (3) | TestTheCoreSizesOfTheDirections: `a_core_axis_of_size_one_raises`; TestTheUniformTwins: `the_point_twins`, `the_tangent_twins` | B. Input: `from_t3(x).data`, or none |

### test_sampling_messages.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (7) | TestTwoPiecesAreTheWhole: `ragged`, `uniform`; TestTheForms: `a_vector_is_the_message_that_does_not_move`, `no_plain_part_is_zero`, `parts_that_are_not_read_pass`, `an_open_leg_beside_a_message`, `what_is_refused` | B. Input: `from_t3(x).data`, or none |

### test_sampling_typed.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| not covered (2) | TestTheForwardsAndTangents: `the_input_law_on_all_36`, `the_jet_law_on_the_24_with_jets` | F for the uniform rows. Transformation laws of samples and values |

### test_sampling_uniform.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (1) | TestTheCarriedCases: `an_entries_index_at_W_0` | B. Input: `from_t3(x).data`, or none |

### test_scale_by_stack_of_numbers.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (2) | TestOnePerStackElement: `operators`, `unstacked` | F. `TestAgainstDense.test_scaling` |
| not covered (1) | TestRefused: `operators` | F |
| protects the backend (3) | TestOnePerStackElement: `backend`, `under_jit`; TestRefused: `backend` | B. Input: `from_t3(x).data`, or none |

### test_sharing.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (1) | TestUniformSharedTangentStacked: `frontend_shared_geometry_stacked` | F. `test_ut3_manifold.TestSharedManifold` |
| weaker (3) | TestUniformSharedGeometry: `one_layer_per_call`; TestUniformShared: `uniform_checker_per_element_and_safe_mode`; TestSharedGeometryLayerGuards: `wrong_layer_point_and_frame_raise` | F. Missing: a verdict for each element of a stack; mixed layers |
| not covered (10) | TestUniformShared: `grouped_ut3svd_matches_ragged`, `grouped_ut3svd_varying_ranks_across_stack`, `grouped_ut3svd_garbage_robust`, `shared_adjustment_and_uniform_minimal`; TestCompanionAcrossLayers: `tied_projection_through_a_converted_frame`; TestTiedArithmeticAndCounts: `linear_combinations_stay_tied`, `a_stack_scaled_by_its_own_numbers`, `the_dimension_is_that_of_the_tied_vectors`, `minimal_ranks_of_a_tied_t3`, `per_element_of_a_uniform_stack` | F |
| protects the backend (11) | TestUniformSharedTangent: `companion_matches_ragged_and_dense`, `tied_projection_matches_ragged`, `tied_retract_matches_ragged`, `mean_post_pass_matches_ragged_slices`, `garbage_robust_tangent_ops`; TestUniformShared: `dispatch_anchor_none_and_singletons`; TestUniformSharedTangentStacked: `tied_projection_stacked_matches_ragged`, `tied_retract_stacked_matches_ragged`, `tied_embedding_stacked_matches_ragged`, `corewise_tied_post_pass_stacked_matches_ragged`, `garbage_robust_stacked` | Companion, tied projection and retraction on raw data. Input: `from_t3(x).data`, `UT3Frame(...)` |
| waits (7) | TestSharedGeometry: `gradient_consistency`, `fitting_model_gates_and_tied_pipeline`; TestUniformSharedGeometry: `trajectories_match_ragged_and_recovery_stays_tied`, `model_invariants_match_ragged`, `regularizer_uses_the_precomputed_companion`; TestWeightsSharing: `uniform_twin_masked_and_garbage_robust`; TestSharedLocalModelTakesTiedVectors: `untied_vector_raises_in_safe_mode_only` | Fits, optimizers, weights or augmented frames |

### test_transposes_typed.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| not covered (2) | TestTheInputLaw: `all_42`; TestTheJetLaw: `the_24_with_jets` | F for the uniform rows. The same, for transposes |
| protects the backend (1) | TestTheSignatures: `each_of_the_42_takes_c` | B. Input: `from_t3(x).data`, or none |

### test_tucker_tensor_train.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| not covered (1) | TestTuckerTensorTrain: `load_takes_the_name_given_to_save_and_names_the_class_saved` | F |

### test_tucker_tensor_train_arguments.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| weaker (1) | TestNewlyRefused: `a_t3_of_the_other_layer` | F. Missing: six members given the other layer (new: `norm`) |

### test_two_paddings.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| weaker (1) | TestTwoPaddings: `ranks_padded_wider` | F. Missing: three wider paddings of the second operand |
| not covered (2) | TestTwoPaddings: `a_t3_projected_onto_a_tangent_space`, `a_point_and_its_tangent_moved` | F |
| protects the backend (1) | TestTwoPaddings: `packed_vectors` | B. Input: `from_t3(x).data`, or none |

### test_type_patterns_named.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (27) | TestRaggedObjects: `every_named_pattern_is_a_type_pattern`, `t3`, `two_t3s_with_their_own_ranks`, `the_classes_state_the_named_patterns_on_their_fields`, `tt_chain_in_both_forms`, `frame_centers_coordinates`, `corewise_coordinates`, `weights`, `integer_arguments`, `boundaries_of_the_algebra`; TestUniformObjects: `uniform_t3`, `uniform_frame_centers_coordinates`, `uniform_corewise_coordinates`, `uniform_weights`; TestEitherForm: `t3_in_both_forms`, `frame_centers_coordinates_in_both_forms`, `corewise_coordinates_in_both_forms`; TestWorkedExamples: `01_t3_zeros`, `02_left_svd`, `03_nu_step_has_no_call_and_its_values_come_from_its_callers_parse`, `04_tt_zipper_left_to_right`, `05_tv_retract`, `06_tv_to_dense`, `07_probe_data_metric`, `08_tv_probe_transpose`, `09_t3_to_ut3`, `10_the_helper_that_only_validates_is_its_callers_parse` | B. Input: `from_t3(x).data`, or none |

### test_uniform_base_point_cotangent.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (14) | TestBasePoint: `converters_round_trip`, `stack_unstack_reverse`; TestTangent: `allclose_normalized_and_coordinate_dot`, `project_ambient_and_transport`, `randn`; TestCotangent: `pair_riesz_and_transpose_against_ragged_and_dense`, `white_noise_covector_and_allclose`; TestGappyAndVaryingRanks: `gappy_masks`, `ranks_varying_across_the_stack`; TestGuards: `coordinate_dot_refuses_another_frame`; TestSharedGeometry: `base_point_both_layers`, `members_against_ragged`, `transport`; TestOneLayerPerCall: `a_cotangent_is_refused_where_a_tangent_is_required` | F. `TestMetric`, `TestFramesAndPoints`; `test_ut3_manifold.TestManifold.test_the_metric`, `.test_transport`, `TestSharedManifold.test_tied_vectors`, `.test_projections` |
| weaker (10) | TestBasePoint: `to_ut3_as_tangent_and_consistency`, `native_orthogonalization_is_the_point`, `save_load_and_allclose`; TestTangent: `gauged_inner_norm_against_ragged_and_dense`, `retract_against_ragged_and_dense`; TestCotangent: `converters_save_load`; TestGuards: `tied_masks_are_checked_in_every_mode`; TestOneLayerPerCall: `manifold`, `shared`, `a_companion_of_the_other_layer` | F. Missing: `d` = 1, 2, 4 with a point of norm 37; `retract` against the T3-SVD of the dense tensor; saving; tied masks refused in unsafe mode too; the layers mixed, member by member (new: two members) |
| not covered (4) | TestGuards: `retract_refuses_a_tangent_at_another_frame`, `project_ambient_requires_an_orthonormal_frame`; TestSaveLoadRefusesAnotherClass: `both_layers`; TestSharedGeometry: `shared_retract_gauges_its_vector` | F |
| not applicable (1) | TestOneLayerPerCall: `one_layer_arguments` | About the bundle, or an option that is gone |

### test_uniform_chain_functions.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (3) | TestTheMethodsMask: `at_a_point`, `at_a_frame`, `concatenate_a_generator` | F. junk in `TestSampling`, `TestAgainstDense`; negative indices too |
| not covered (1) | TestTheShape: `two_shapes_are_refused` | F |

### test_uniform_direct_sum.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (2) | TestDirectSum: `the_legs_and_masks_are_joined_and_no_slot_moves`, `in_one_environment_it_is_the_ragged_sum` | F. `TestAgainstDense.test_the_methods_of_both` |
| weaker (5) | TestDirectSum: `the_pieces_of_a_cut_chain`, `over_a_stack`, `plus_and_minus_are_refused`; TestAllclose: `two_forms_of_one_tensor`, `closed_with_ones_by_default` | F. Missing: `direct_sum_stack` over all axes, `(1, 0)`, `-1`, `()`; the refusal of numbers and `sum([x, y])`; default closing with other legs |
| not covered (3) | TestDirectSum: `closed_by_the_joined_vectors_it_is_the_sum`; TestAllclose: `an_open_leg_is_compared_slot_for_slot`, `open_legs_of_two_widths` | F |
| protects the backend (1) | TestAllclose: `the_norm_of_the_difference` | B. Input: `from_t3(x).data`, or none |

### test_uniform_legs.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (5) | TestLegsStay: `the_frame`; TestCutting: `the_masking`, `reverse`, `widened`, `a_seam_whose_masks_agree` | F. `TestAgainstDense.test_the_methods_of_both`, `.test_a_piece_has_its_legs_open`; `TestTangents.test_orthogonal_representations`, `.test_the_methods_that_move_slots` |
| weaker (14) | TestLegsStay: `a_t3_in_a_t3_out`, `retract`; TestALegIsAsWideAsThePadding: `dense_and_norm`, `sampling`, `transposes`, `tangents`; TestTheChainOfATangent: `closed_by_the_points_vectors`, `joined_to_the_points_legs`, `a_frame_with_more_legs_on_one_side`, `transported`; TestCutting: `a_seam_whose_masks_differ_is_refused`, `a_seam_of_frames`; TestWhereTwoLegsMeet: `other_slots_are_refused`, `the_t3_of_a_tangent` | F. Missing: end masks compared after every function (19 functions, 6 structures, legs of different sizes across a stack); vectors on both legs and per element; the message of a seam (bond and slots); `d` = 1, 2 |
| not covered (11) | TestALegIsAsWideAsThePadding: `squash_tails_leaves_slot_0`, `inner`, `a_projection_meets_the_frame_slot_by_slot`, `compiled`; TestTheChainOfATangent: `the_masks`, `cut_in_two`; TestCutting: `what_keeps_the_tensor`, `a_multiple`; TestWhereTwoLegsMeet: `the_same_slots`, `a_closed_leg_meets_nothing`, `a_matrix_beside_an_open_leg` | F |
| protects the backend (8) | TestALegIsAsWideAsThePadding: `messages`, `the_data_of_an_open_leg`; TestTheChainOfATangent: `every_site_is_one_block_core`, `projected_onto_the_points_frame`; TestFramesAreCompactedAroundTheLegs: `compact_frame`, `a_leg_is_not_cut`, `the_aligned_frame`; TestAFitLeavesTheSlotOfALeg: `the_frame_at_the_zero_tensor` | Engine messages, block cores, compaction. Input: a hand-built `UniformTuckerTensorTrain(...)`, only its `.data` |
| waits (5) | TestLegsStay: `uniform_minimal`; TestAFitLeavesTheSlotOfALeg: `every_optimizer`, `compiled`, `a_given_base_point_is_on_the_legs_of_its_point`, `an_augmented_start` | Fits, optimizers, weights or augmented frames |

### test_uniform_manifold.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (61) | TestStructureAndInference: `unstacked_structure`, `frame_stack_inference`, `tangent_stack_inference`, `tangent_plus_frame_stack_inference`, `validate_rejects_incompatible_coordinates`; TestVectorSpace: `add_sub_scale_neg`, `add_requires_same_frame`, `same_frame_ignores_padding`, `add_requires_same_stack`; TestCoordinateMetricVsRagged: `corewise_norm_matches_ragged`, `corewise_inner_matches_ragged`, `normalized_unit_norm`, `coordinate_norm_ignores_garbage_padding`; TestCheckersAndDimension: `is_orthogonal_matches_frame`, `minimal_rank_checkers_delegate`, `tangent_space_dimension_stacked_array`, `dimension_shared_with_K_is_frame_stack_shaped`; TestReverseAndDtype: `reverse_reverses_both`; TestConstructors: `zeros_is_additive_identity`, `zeros_K_stack_masks_match_frame`, `unit_is_nonzero_single_entry`; TestStackUnstack: `unstack_stack_tangents_roundtrip`, `unstack_stack_tangents_over_frame_stack`, `stack_tangents_requires_same_frame`, `unstack_stack_frame_roundtrip`, `stack_frame_varying_C_ranks`, `varying_C_corewise_norm_per_element_vs_ragged`, `K_stack_equivalence_vs_ragged`, `sum_tangents_all`, `sum_tangents_single_axis`; TestDoubledRankToDense: `structures_and_stacks`, `frame_and_tangent_stacks`, `varying_C_ranks`, `to_ut3_is_doubled_uniform_t3`, `jit_to_dense`; TestExactMasks: `stack_unstack_preserves_masks`; TestGarbageInputRobustness: `tangent_to_ut3`, `metric_and_gauge_methods`; TestGauge: `is_gauged_false_then_true`, `oblique_gauge_preserves_tangent`, `varying_C`; TestCrossLayerConverters: `to_t3tangent_unstacked`, `roundtrip_preserves_tangent`, `to_t3tangent_stacked_tree`, `from_t3tangent_K_stacked`, `varying_C_to_t3tangent_tree`; TestUniformManifoldGeometry: `base_point`, `riesz`, `gauged`, `inner_and_norm`, `inner_and_norm_gauge_their_operands`, `project_ambient`, `transport`, `randn_is_gauged`; TestUniformCorewiseGeometry: `base_point_is_the_point`, `riesz_is_the_identity`, `inner_and_norm`, `retract`; TestKStackedTransportAndProjection: `k_stacked_transport_and_project_ambient_match_ragged`; TestUniformNoGaugePrecondition: `ungauged_tangents`, `garbage_padding_is_dont_care` | F. `TestTangents`, `TestMetric.test_gauge`, `.test_dots_and_norms`, `.test_closeness`; `test_ut3_manifold.TestManifold`, `TestCorewise.test_the_core_space` |
| weaker (11) | TestCheckersAndDimension: `tangent_space_dimension_unstacked_int_matches_ragged`; TestReverseAndDtype: `to_jax_to_numpy_roundtrip`; TestPytree: `flatten_unflatten_roundtrip`, `jit_corewise_norm`; TestGarbageInputRobustness: `retract`; TestRetract: `stacks`, `varying_C_ranks`; TestGauge: `gauge_residual_matches_ragged`; TestUniformManifoldGeometry: `retract`, `requires_orthonormal_frame`; TestUniformNoGaugePrecondition: `jax_round_trip` | F (`TestRetract` B). Missing: ranks of `retract` equal to the ragged ones, per element; `retract` at 8 stack and padding configurations (new: one); the dimension is an `int`; gauge residual against ragged; pytree round trip of a tangent; `randn` and shared members in the table of orthonormality |
| not covered (15) | TestVectorSpace: `add_requires_same_masks`; TestReverseAndDtype: `copy_is_independent`; TestStackUnstack: `stack_frame_requires_matching_padded_dims_and_K`, `stack_frame_jax_supercores_host_masks`; TestDoubledRankToDense: `one_mode`, `the_zero_tensor`; TestExactMasks: `doubled_masks`, `doubled_masks_varying_C`; TestRetract: `jit_retract`; TestGauge: `jit_gauge`; TestCrossLayerConverters: `from_t3tangent_widths_are_named_by_side`; TestUniformManifoldGeometry: `project_ambient_dense_raises`; TestUniformGaugeResidualIsRelative: `scale_invariance_and_tiny_ungauged`; TestKStackedTransportAndProjection: `frames_and_tensors_padded_to_different_mode_widths`; TestUniformNoGaugePrecondition: `near_cancelling_difference` | F (`TestExactMasks` through `to_ut3`) |
| protects the backend (16) | TestCoordinateMetricVsRagged: `ufv_corewise_inner_backend_entry_point`, `ufv_corewise_inner_garbage_robust`; TestExactMasks: `retract_masks_are_prefix`, `gauge_preserves_masks`, `project_masks_are_gauge_masks`; TestGarbageInputRobustness: `gauge`, `gauge_residual`, `project`; TestGauge: `orthogonal_gauge_matches_ragged_dense`, `jit_oblique_scan`; TestProjectOntoTangent: `unstacked_same_and_different_ranks`, `C_stacked`, `varying_C`, `jit_project`; TestUniformGaugeResidualBackend: `scale_none_is_the_pre_s7b_residual`, `explicit_scale_floor_and_shape_check` | Backend functions on `.data`; the class builds inputs and densifies |
| not applicable (5) | TestStructureAndInference: `repr_and_data`; TestConstructors: `zeros_like`; TestPytree: `jit_identity_keeps_masks_concrete`; TestUniformManifoldRandnPadding: `randn_zero_padding_keyword`; TestUniformCorewiseGeometry: `randn_zero_padding_keyword` | About the bundle, or an option that is gone |

### test_uniform_probing.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (13) | TestUT3TangentForward: `probe`, `apply`, `entries`; TestUT3TangentTranspose: `probe_transpose_adjoint`, `apply_transpose_adjoint`, `entries_transpose_adjoint`, `sum_over_probes_is_W_sum`; TestUT3CorewiseTranspose: `apply_corewise`, `entries_corewise`, `probe_corewise`; TestUT3ProbingHardening: `forward_garbage_robust`, `transpose_garbage_robust`, `corewise_garbage_robust` | F. `TestSampling.test_values_of_a_tangent`, `.test_transposes_at_a_frame`, `.test_transposes` |
| weaker (11) | TestUT3TangentForwardDerivatives: `probe`, `apply`, `entries`, `no_probe_stack`; TestUniformT3PlainDerivatives: `probe`, `apply_entries`; TestUT3TangentTransposeDerivatives: `apply_transpose_adjoint`, `entries_transpose_adjoint`, `sum_over_probes_is_W_sum`; TestTransposesOnTheRealSlots: `tangent_transposes`, `corewise_transposes` | F. Missing: jets with C and K (new: one unstacked case, no `entries`, transpose of `apply` only); the real block against ragged to 1e-12 over nine frames, one not minimal |
| not covered (8) | TestUT3TangentForward: `no_probe_stack`; TestUT3TangentTransposeDerivatives: `probe_transpose_adjoint`; TestUT3CorewiseTransposeDerivatives: `apply_corewise`, `entries_corewise`, `probe_corewise`; TestUT3DerivativeHardening: `forward_garbage_robust`, `transpose_garbage_robust`, `corewise_garbage_robust` | F. Jets in the corewise transposes; junk with jets; W = () |
| not applicable (3) | TestUT3TangentTranspose: `transpose_masks_are_gauge`; TestUT3ProbingHardening: `transpose_exact_masks`; TestUT3DerivativeHardening: `transpose_exact_masks` | About the bundle, or an option that is gone |

### test_uniform_tangent_vectors.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (51) | TestUT3Frame: `construct_and_structure`, `validate_rejects_bad_supercore`, `apply_masks_zeros_padding`, `apply_masks_idempotent`, `pytree_roundtrip`, `jit_over_frame_keeps_masks_concrete`; TestUT3Tangent: `construct_and_structure`, `masked_coordinates_zero_the_padding`, `pytree_roundtrip`; TestTangentAtFrameStacks: `tangent_K_stack_passes`, `tangent_K_plus_C_stack_passes`; TestUt3OrthogonalRepresentations: `unstacked_roundtrip_reconstructs_x`, `stacked_roundtrip_per_element`; TestCrossLayerConverters: `from_t3frame_roundtrip_unstacked`, `from_t3frame_roundtrip_stacked`, `from_t3frame_extra_padding_still_roundtrips`, `from_t3tangent_roundtrip_unstacked`, `from_t3tangent_roundtrip_stacked`; TestBasePointAndDtype: `to_ut3_reconstructs_base_point`, `to_ut3_matches_to_dense_and_x`, `to_ut3_stacked`, `frame_of_the_orthogonal_representation`; TestStackUnstack: `frame_stack_is_inverse_of_unstack`, `base_point_stack_is_inverse_of_unstack`, `tangent_stack_frame_is_inverse_of_unstack_frame`, `tangent_stack_tangents_is_inverse_of_unstack_tangents`, `frame_unstack_leaves_reconstruct_per_element`, `unstacked_unstack_returns_single_object`, `stack_heterogeneous_ranks`; TestCoordinateLinearAlgebra: `vector_space_ops_match_ragged`, `ops_preserve_the_frame`, `sum_tangents_matches_ragged`, `sum_tangents_over_varying_ranks_ignores_garbage`, `zeros_is_the_zero_tangent_at_frame`, `randn_pairs_with_frame_stacked`, `unit`, `allclose`; TestReverse: `base_point_reverse_commutes_with_to_t3basepoint`, `frame_reverse_commutes_with_to_t3frame`, `reverse_involution`, `tangent_reverse_commutes_and_involution`, `random_orthogonal`; TestUT3FrameCheckers: `is_orthogonal_matches_oracle`, `minimal_rank_checkers_match_oracle`, `is_consistent_matches_oracle`, `allclose`; TestPadSafeFrame: `frame_gauge_equivalent_to_ragged`; TestGarbageInputRobustness: `orthogonal_representations_garbage_robust`, `base_point_methods_garbage_robust`, `base_point_to_t3basepoint_stacked_garbage_robust`, `tangent_garbage_robust` | F. `TestTangents.test_to_dense`, `.test_orthogonal_representations`, `.test_linear_combinations`, `.test_the_methods_that_move_slots`; `TestFramesAndPoints.test_ragged_and_back`, `.test_a_point`, `.test_frames_compared_at_the_slots_in_use`; `TestJax` |
| weaker (12) | TestUT3Tangent: `validate_rejects_bad`; TestCrossLayerConverters: `padded_sizes_below_raise`; TestBasePointAndDtype: `frame_dtype_copy_repr`, `base_point_dtype_copy_repr`, `tangent_dtype_copy_repr`; TestCoordinateLinearAlgebra: `sum_tangents_axis_follows_numpy_semantics`; TestUT3FrameCheckers: `is_orthogonal_mixed_stack`, `consistency_residual_matches_the_ragged_one`, `is_consistent_mixed_stack`; TestNonMinimalUniformFrame: `frame_on_non_minimal_points`; TestTheClassesParseTheirParts: `a_frame`, `coordinates_and_centers` | F. Missing: widths `N`, `nD`, `nU`, `rR` too small (new: `rL`); `copy` independent of the original; an axis out of range; a mixed stack for the residuals; the residual of an arbitrary point against ragged; ranks of the four stores against ragged on non-minimal points; the table of misfits |
| not covered (18) | TestUT3Frame: `validate_rejects_bad_shape_tuple`, `stores_are_named_by_side`; TestUT3Tangent: `stores_are_named_by_side`; TestTangentAtFrameStacks: `frame_stack_not_suffix_raises`; TestCoordinateLinearAlgebra: `precondition_same_structure_different_masks`; TestReverse: `random_orthogonal_like_matches_structure`; TestSaveLoad: `frame_save_load`, `base_point_save_load`, `tangent_and_cotangent_save_load`, `load_use_jax_keeps_masks_host`; TestUT3FrameCheckers: `is_consistent_forms_no_dense_tensor`; TestRetractAtWideLegs: `an_open_right_leg_wider_than_the_padding_of_the_left_cores`; TestPadSafeFrame: `frame_full_rank_on_real_block`, `t3svd_gauge_frame_full_rank_on_real_block`, `shared_t3svd_gauge_frame`, `deterministic`; TestTheClassesParseTheirParts: `two_tangents_with_other_stacks`, `a_tensor_of_other_mode_sizes_is_refused` | F, but for `TestPadSafeFrame`, whose reading goes to the backend |
| protects the backend (1) | TestUt3OrthogonalRepresentations: `backend_path_on_raw_data` | B. Input: `from_t3(x).data`, or none |
| not applicable (5) | TestUT3Frame: `data_layout`; TestUT3Tangent: `data_layout`; TestTangentAtFrameStacks: `the_masks_are_constant_along_K`; TestCoordinateLinearAlgebra: `randn_zero_padding_keyword`; TestUT3FrameCheckers: `consistency_residual_is_computed_once` | About the bundle, or an option that is gone |

### test_uniform_tucker_tensor_train.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| covered (23) | TestUniformTuckerTensorTrain: `to_dense_matches_ragged`, `roundtrip_t3_ut3_t3`, `apply_masks_preserves_tensor`, `padding_is_dont_care`, `reverse`, `squash_tails_preserves_tensor`, `unstack_stack_roundtrip`, `unstack_leaves_match_elements`, `varying_rank_stack`, `scale_neg`, `direct_sum_different_ranks`, `direct_sum_stack`, `entries`, `apply_and_probe`, `sum_full`, `already_left_orthogonal_is_checked_in_safe_mode`, `zeros`, `ones`, `save_load_roundtrip`, `save_load_varying_rank_stack`; TestPaddedSizesBelowRanks: `sizes_at_or_above_keep_the_tensor`; TestUniformGarbageAndDegenerate: `squash_and_arithmetic_are_garbage_robust`; TestStructuralGuards: `mul_is_scalar_only` | F. `TestAgainstDense.test_values`, `.test_scaling`, `.test_the_methods_of_both`, `.test_functions_that_return_a_t3`, `.test_ragged_and_back`, `.test_constructors_and_files`; `TestTangents.test_a_claim_of_orthogonality_is_checked` |
| weaker (17) | TestUniformTuckerTensorTrain: `structure`, `inner`, `norm`, `orthogonalize_matches_ragged`, `orthogonalize_non_minimal`, `t3svd_no_truncation`, `t3svd_truncation`, `rank_adjustment_sweep`, `rank_adjustment_sweep_is_lossless_on_any_input`, `t3svd_assume_orthogonal_is_checked_in_safe_mode`, `is_left_right_orthogonal`, `randn_structure_and_matches_ragged_roundtrip`; TestPaddedSizesBelowRanks: `sizes_below_raise`; TestReviewC13Uniform: `mode_sizes_that_differ_are_refused_at_any_padded_width`; TestExactOutputMasks: `t3svd_and_sweep_masks_match_ragged`, `direct_sum_masks_exact_concatenation`, `direct_sum_stack_masks_match_ragged` | F. Missing: ranks and masks compared with the ragged result; caps `(None, 2)`, `(3, 2)`, `(2, None)`, stacks; the other direction; `d` from 1 to 4 (60 random structures); `use_orthogonalization=False`; `n`, `r`, `N` too small; mode sizes that differ at two widths; left form not right form; `t3svd(assume_orthogonal=True)` on an input that is |
| not covered (20) | TestUniformTuckerTensorTrain: `t3svd_at_any_norm`, `t3svd_assume_orthogonal`, `t3svd_non_minimal`, `t3svd_per_stack_max_ranks`, `t3svd_has_no_rtol_atol`, `validate_raises_on_bad_shape`, `validate_raises_on_nonbool_mask`, `validate_raises_on_bad_shape_tuple`, `zeros_default_ranks`, `randn_per_stack_element_ranks`, `zeros_per_stack_element_ranks`, `randn_scalar_rank_spec`, `constructor_bad_rank_spec_raises`, `to_numpy_and_copy`; TestUniformGarbageAndDegenerate: `d1_degenerates_to_vector`; TestStructuralGuards: `stack_rejects_mismatched_pads`, `truediv_is_scalar_only`, `minimal_ranks_are_host_numpy`; TestExactOutputMasks: `orthogonalization_masks_match_ragged`, `varying_rank_stack_per_element_masks` | F |
| protects the backend (4) | TestUniformTuckerTensorTrain: `masks_value_hash_eq`, `backend_only_on_data`; TestUt3svdSupercores: `direct_call_matches_ragged`, `skip_orthogonalization` | `UT3Masks` is shared; the others compare backend and frontend, or call `ut3svd_supercores`. Input: `from_t3(x).data` |
| not applicable (1) | TestUniformTuckerTensorTrain: `sum_partial_raises` | About the bundle, or an option that is gone |

### test_uniform_weighted.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| not covered (1) | TestUniformNormGradients: `grad_is_finite_and_matches_finite_differences` | F |
| waits (33) | TestUT3WeightsConversion: `roundtrip_and_masks`, `masks_are_host_numpy`; TestUT3AbsorbAndNorm: `absorb_equals_ragged`, `absorb_preserves_masks_and_shape`, `weighted_norm_inner_equal_ragged`, `garbage_padding_is_inert`; TestUT3WeightsElementwise: `reciprocal_sqrt_match_ragged_and_stay_finite`, `naive_reciprocal_would_blow_up`, `reciprocal_does_not_guard_real_zeros`; TestUT3WeightsPreconditions: `mask_mismatch_is_rejected`, `wrong_pad_is_rejected`, `validate_raises`; TestUT3WeightsCombine: `concatenate_equals_ragged`, `kronecker_equals_ragged`, `concatenate_mask_is_exactly_the_concatenation`, `kronecker_mask_is_the_strided_outer_product`, `combine_masks_stay_host_numpy`; TestUT3WeightsFromSvd: `from_ut3svd_matches_ragged`, `from_ut3svd_padded_above`, `from_ut3svd_reciprocal_is_the_gk_metric`; TestUT3WeightsDispatch: `jit_absorb_and_norm`, `jit_frontend_pytree`; TestUT3FrameWeights: `padded_sizes_below_raise`, `weighted_norm_inner_equal_ragged`, `C_weight_equals_K_tiled_weight`, `all_ones_metric_is_corewise_norm`, `absorb_weights_and_gauge`, `roundtrip_and_from_ut3weights`, `gk_metric_end_to_end`, `reciprocal_padding_is_guarded`, `frame_like_precondition`, `mask_mismatch_is_rejected`, `masks_stay_host_numpy` | Fits, optimizers, weights or augmented frames |

### test_uniform_widths.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| protects the backend (6) | TestWidths: `retract_in_an_optimizer`; TestAugmentedFrameWidths: `augmented_frame`, `a_pass_keeps_the_widths`, `the_loop_runs_at_one_width`, `augmented_start`, `a_target_above_the_widths` | B. Input: `from_t3(x).data`, or none |
| waits (1) | TestAugmentedFrameWidths: `the_frontend` | Fits, optimizers, weights or augmented frames |

### test_weighted.py

| Category | Methods | How, and by which new test or what is missing |
|---|---|---|
| waits (1) | TestT3svdFrameGauge: `uniform_twin_matches_ragged` | Fits, optimizers, weights or augmented frames |

## What was not read, and other limits

- **Read in full**: the two new files; `test_uniform_tucker_tensor_train`, `test_uniform_tangent_vectors`, `test_uniform_manifold` (all but a few lines), `test_two_paddings`, `test_scale_by_stack_of_numbers`, `test_uniform_direct_sum`, `test_frame_edge_cases`. **All but the last methods or helpers**: `test_uniform_base_point_cotangent`, `test_uniform_legs`, `test_boundary_arguments_ut3`, `test_boundary_rule_frames`, `test_genuine_end_cores`, `test_corewise_vectors`, `test_uniform_probing`, `test_anchor_tangent_geometry`, `test_packed_frontend`, `test_frontend_sampling`, `test_equality_semantics`.
- **Read in part**: `test_sharing` (the uniform classes; the end of the stacked class not), `test_dispatch` (about twenty uniform methods), `test_properties` (the geometries, half of the rest), `test_uniform_widths`, `test_uniform_chain_functions`, `test_sampling_messages`; in the remaining `backend/` and sampling files only the methods that name an old class themselves.
- **By name only, not by body**: the files marked "waits" (`test_fitting`, `test_optimizers_frontend`, `test_plan`, the least-squares and oracle files, `test_uniform_weighted` but for the gradients), `test_type_patterns_named` and `test_ragged_sequences` but for a few methods, `test_sampling_typed`, `test_transposes_typed`, `test_laws_from_comments`, `test_properties_of_*`, the backend's curvature, optimizer and augmented-frame files, `tests/oracle_sweeps/`.
- `test_transposes_typed`, `test_laws_from_comments`, `test_jax_absent` and the rest of `test_properties` were also tried and failed for reasons of place (they look for files beside `tests/`) or because the adapter's classes state no types. They say nothing either way.
- The scan is static. It misses a method that reaches an old class only through a library function, and counts one that shares a `setUp`.
- The signature test mode of CI (`T3TOOLBOX_TYPE_TEST_MODE`) was not run. It checks the stated types of what the new functions return, on the values the new tests pass, and some faults above might be seen there.
- The full suite was not run.
