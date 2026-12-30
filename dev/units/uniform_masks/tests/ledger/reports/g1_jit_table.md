# Ledger, group g1_jit_table: `tests/test_dispatch.py`

This file checks, function by function, that the library runs under jax and under `jax.jit`. I read all of it. The full list is `ledger.tsv`.

## Result

- **No row is of the kind `uniform`, and there is no `carry` and no `ask`.** Every row is a function tried under jax (`vehicle`) or belongs to the old classes (`old-class`). What has no counterpart is proposed as `convert`: the same test, with the new objects.
- **About a quarter of the rows are already held on the new package**, nearly all by one loop: `tests/test_ut3_traced_masks.py`, which compiles almost every function that takes masks and compares numbers. The new files in `tests/uniform/` hold almost none of this, so `tests/test_ut3_traced_masks.py` has to stay, with `tests/test_ut3.py::TestJax`, `tests/test_ut3_fitting.py` and `tests/backend/test_traced_masks.py`.
- **156 rows need a test on the new package**; they come to 33 lines below. **45 rows only need their arrays made another way.**
- I tried most of the 156 on the new package in scratch scripts. Everything I tried runs. The fits have the numbers of numpy to rounding; an equal plan and a second run compile nothing. Not tried, only read: the `compiled=` loop and `compiled=False`, a shared or weighted model as an argument, how accurate `plan_within` is, one model at a time, and the augmented frames with inputs on jax.

## Counts

| | |
|---|---|
| Test methods in the file | 158, of which 157 can run (see "What looks wrong") |
| Tests with a row | 67 |
| Tests of the uniform layer that stay as they are, no row | 27: 25 on raw arrays or packed arrays, 2 on the new package (`test_jit_widened_frames_and_vectors`, `test_jit_vectors_by_a_stack_of_numbers`) |
| Tests that do not touch the uniform layer | the other 63 |

| Kind | Rows | Held: yes | partly | no |
|---|---|---|---|---|
| `vehicle` | 275 | 74 | 56 | 145 |
| `old-class` | 10 | 0 | 0 | 10 |
| `uniform` | 0 | 0 | 0 | 0 |
| **all** | **285** | **74** | **56** | **155** |

A row is one case of a table. Where one test makes several calls to the backend on arrays from an old object, they share a row.

The 10 `old-class` rows are proposed as `drop`. Nine say that the masks inside an object stay on the host when a jitted function returns it (or when a compiled fit calls back), and one that no mask is a leaf of a model. In the new design the caller holds the masks, and they may be on jax.

## To convert: a test on the new package is missing

Each line gathers the ledger rows with one claim. "Rows" says how many, and how far they are held today.

| # | Claim | From | Rows | Proposal |
|---|---|---|---|---|
| 1 | The functions that take masks also run under `jax.jit` with the masks closed over as constants (the usual form). Today they are compiled with traced masks; a few are compiled with constant ones | every case held by that table | 1 (1 partly) | One line in the loop over the table `CALLS` of `tests/test_ut3_traced_masks.py`: compile each call that way too. This one matters most: it stands behind every row marked held |
| 2 | `inner`, `allclose` and `direct_sum` of two T3s with a stack, stored at different widths, run under jit | `test_jit_uniform_sums_and_weights` | 3 (3 partly) | Two T3s of other widths and a stack, in the same table; `direct_sum` in `tests/test_ut3.py::TestJax` |
| 3 | `jax.grad` of `inner` works where the call first evens out different widths | `test_jit_uniform_sums_and_weights` | 1 (1 no) | Beside the row above |
| 4 | The metric, the projections, `riesz`, `tangent_pair`, `transport`, `tangent_to_dense` with open legs, and the two `squash_tails` of a point and a tangent run under jit at wide boundary legs | `test_jit_boundary_arguments` | 10 (10 partly) | A problem with wide legs in the table `CALLS` of `tests/test_ut3_traced_masks.py`. The backend table has one |
| 5 | The conversions run under jit: `from_t3`, `from_t3frame`, `from_t3basepoint`, `from_t3tangent`, `from_t3cotangent`, their reverses with the masks closed over, and `from_`/`to_t3corewisetangent` | `test_jit_the_corewise_conversions`, `test_jit_uniform`, `test_jit_cross_layer_fv_converters` | 11 (11 no) | A small table of conversions. The table of traced masks leaves them out, since they refuse traced masks |
| 6 | The methods that take no masks run under jit: `segment`, `concatenate`, `stack`, `unstack`, `widened`, `narrowed`, `direct_sum_stack`, `unscale_modes` of a T3; `reverse`, `segment`, `as_tangent`, `sum_tangents`, multiples and sums of frames, points and vectors | `test_jit_uniform_sums_and_weights`, `test_jit_boundary_arguments`, `test_jit_ut3_functions_of_the_chain`, `test_jit_ut3_unscale_modes`, `test_jit_corewise_vectors_and_geometry`, `test_jit_uniform`, `test_jit_uniform_boundary_arguments`, `test_jit_cross_layer_fv_converters`, `test_jit_uniform_geometry`, `test_jit_coordinate_linear_algebra`, `test_jit_uniform_frame_helpers` | 25 (23 no, 2 partly) | A table of methods under jit. Their backend functions are mostly tested; the methods are thin |
| 7 | Sampling with `incoming_left=` and `incoming_right=`: a traced vector (one for each sample, or one for all) and open legs run under jit, the values are those of numpy, and the gradient with respect to the vector is right (7 cases) | `test_jit_sampling_with_boundary_data` | 7 (7 no) | A table of such calls |
| 8 | Each of the 18 sampling functions hands `compiled=` to the engine and gives the same values either way; on jax `compiled=False` makes no program (checked for 8 of them) | `test_the_sampling_methods_take_compiled` | 18 (18 no) | The same loop over the functions of the package |
| 9 | `pushforward_boundaries` and `tangent_to_ut3_boundaries` run under jit, with open legs and with a traced closing vector, also as the legs of `project_ambient` and `to_dense` | `test_jit_corewise_vectors_and_geometry` | 5 (5 no) | In the table `CALLS` of `tests/test_ut3_traced_masks.py`. They take no masks, so its check of completeness does not ask for them |
| 10 | The methods of the geometries that nothing calls under jit: `MANIFOLD.randn` (three forms), `COREWISE.inner`; and plain `COREWISE.riesz` and `COREWISE.base_point` | `test_jit_corewise_vectors_and_geometry`, `test_jit_uniform_geometry` | 7 (4 partly, 3 no) | In the table `CALLS` of `tests/test_ut3_traced_masks.py`. Its check of completeness looks at functions, not at methods of a geometry |
| 11 | A model given as an ARGUMENT to a jitted function compiles once when it is rebuilt at new points: plain, shared, and with a block weight (probes, and probes with jets) | `test_jit_uniform_local_model`, `test_jit_shared_uniform_local_model`, `test_jit_uniform_weighted_gn_model` | 4 (1 partly, 3 no) | In `tests/test_ut3_fitting.py`, where the model is only built inside the jitted function. This is how one writes an optimizer of one's own |
| 12 | `newton_cg(hessian="exact", use_jit=True)` runs on data with jets and a block weight | `test_uniform_exact_newton_cg_use_jit` | 1 (1 partly) | One run in `tests/test_ut3_fitting.py` |
| 13 | `newton_cg(use_jit=True)` on a shared manifold gives tied Tucker factors | `test_jit_shared_uniform_exact` | 1 (1 no) | One run in `tests/test_ut3_fitting.py`, which leaves the shared geometries out |
| 14 | `norm` and `inner` with `use_orthogonalization=False` run under jit | `test_jit_uniform` | 2 (2 partly) | Two lines in the table `CALLS` of `tests/test_ut3_traced_masks.py` |
| 15 | `t3svd` and `rank_adjustment_sweep` with `sharing=` run under jit in the frontend | `test_jit_uniform` | 2 (2 partly) | Two lines in the table `CALLS` of `tests/test_ut3_traced_masks.py`. The backend table has them |
| 16 | `to_dense`, `norm`, `inner` and `squash_tails` with traced closing vectors and open legs, and `t3svd` at wide legs, run under jit on a T3 whose leg masks have gaps | `test_jit_uniform_boundary_arguments` | 6 (6 partly) | A table of such calls |
| 17 | With everything on numpy but the closing vector, the call is made on jax: `jax.grad` of `norm`, `inner` and `to_dense` with respect to the vector works | `test_jit_uniform_boundary_arguments` | 3 (3 no) | Beside the row above |
| 18 | `tangent_add(u, -v, masks)` under jit, and `gauge_residual` of 2.5 times such a difference | `test_jit_uniform_geometry`, `test_jit_coordinate_linear_algebra` | 2 (2 partly) | One line in the table `CALLS` of `tests/test_ut3_traced_masks.py` |
| 19 | `tangent_entries` with a stack of tangents runs under jit | `test_jit_uniform_probing` | 1 (1 partly) | A stack `K` in the problem of the table `CALLS` of `tests/test_ut3_traced_masks.py` |
| 20 | Sampling with jets (`order=`) runs under jit in the frontend: probe and apply, their tangent forms with a stack, and both transposes; also apply at the one-hot vectors of an index (12 cases) | `test_jit_uniform_derivatives` | 12 (12 partly) | `order=(2,)` in the table `CALLS` of `tests/test_ut3_traced_masks.py`. Today only the backend is tried with jets |
| 21 | Eagerly on jax, stacking the pieces of a T3, a frame or a point gives jax supercores, and stacking their masks gives numpy masks | `test_stack_unstack_keeps_masks_host` | 3 (3 no) | Three eager checks beside `tests/test_ut3.py::TestJax` |
| 22 | `UT3FrameMasks` made anew with equal values, as a static argument, do not compile again | `test_mask_rebuild_does_not_recompile` | 1 (1 partly) | One more object in `test_masks_of_a_compiled_function` |
| 23 | `newton_cg(use_jit=True)` on a chunked batch under a plan, also with every setting changed, has the steps of the numpy fit; an equal plan compiles nothing, another plan one CG program | `test_newton_cg`, `test_all_settings_together` | 3 (1 partly, 2 no) | Let `on_layer` of `tests/test_plan.py` give `(x, masks)`, with the geometry of `ut3` |
| 24 | `mc_sgd` and `adam` with `use_jit` and a plan: the steps of the numpy run; one program for each plan | `test_the_stochastic_steps`, `test_the_stochastic_steps_compile_once_per_plan` | 4 (4 no) | The same |
| 25 | The compiled augmented start runs its queries under the plan it is given | `test_augmented_start` | 1 (1 partly) | The same |
| 26 | A second `newton_cg(use_jit=True)` at the same structure compiles nothing, on the manifold and the corewise geometry; `compiled=False` compiles many more | `test_a_second_run_compiles_nothing` | 2 (2 no) | The same |
| 27 | `newton_cg(use_jit=True)` has the steps of the numpy fit in six settings: plain, exact from a given start, shared exact, shared switch, corewise exact, shared corewise; with a regularizer and with timing | `test_the_steps_are_the_numpy_fits` | 6 (2 partly, 4 no) | The same |
| 28 | A negative `curvature_damping` is refused in the same way with and without `use_jit`, and another damping is another program | `test_a_refusal_inside_a_program` | 1 (1 no) | The same |
| 29 | A fit on a chunked batch on jax holds one model at a time | `test_one_model_at_a_time` | 1 (1 no) | The same |
| 30 | What `plan_within` predicts for the memory is what XLA reports, to one percent (exact fit of probes, Gauss-Newton fit of entries) | `test_a_uniform_exact_fit_of_probes`, `test_a_uniform_fit_of_entries` | 2 (2 no) | The same |
| 31 | `augmented_base_point`, `tangent_align_augmented` and `aligned_augmented_frame` with inputs on jax give results on jax, the last one with the frame of numpy | `test_twins` | 4 (2 no, 2 partly) | Inputs on jax, in double precision, in `tests/test_ut3_augmented_frames.py` |
| 32 | `newton_cg` from an augmented start, both with `use_jit`, reaches the loss of the eager run | `test_augmented_start_and_newton_cg` | 1 (1 partly) | `use_jit` in `tests/test_ut3_fitting.py::TestAugmentedStart::test_a_fit_from_it` |
| 33 | `ut3_absorb_weights`, `ut3_weighted_inner`, `ut3_weighted_norm` with `use_orthogonalization=False`, and `weighted_inner` and `absorb_weights` of tangents run under jit | `test_jit_uniform_tensor_weights`, `test_jit_uniform_tangent_metric` | 5 (4 no, 1 partly) | `TestJitUniformWeighted` itself, with `(x, weights, masks)` |

## To convert: only the arrays come from an old class

The call is to the backend and the claim stays as it is. Proposal for all: make the arrays with `ut3.from_t3` or `ut3.MANIFOLD.base_point` and pass `x.supercores`, `x.shape`, `masks.data`. Many go through helpers used by other files too: `uniform` in `tests/_fits.py`, `loop_case` in `tests/backend/test_uniform_augmented_frame.py`, `fit_case` in `tests/backend/test_augmented_start.py`, `_switch_case` in `tests/backend/test_optimizers.py`, `on_layer` in `tests/test_plan.py`. Changing those five settles about a third of the list, and helps the other files that use them.

| Claim | Test |
|---|---|
| UT3Weights.reverse runs under jax.jit | `test_jit_uniform_sums_and_weights [UT3Weights.reverse]` |
| UT3Weights.stack and unstack run under jax.jit | `test_jit_uniform_sums_and_weights [UT3Weights.stack of unstack]` |
| the ut3_* functions of the chain without masks (21 cases, from reverse to zipper_boundary) run under jax.jit with the numbers of numpy | `test_jit_ut3_functions_of_the_chain [21 backend functions]` |
| ut3_unscale_modes runs under jax.jit, also with numpy scales and jax cores, with the numbers of numpy | `test_jit_ut3_unscale_modes [backend]` |
| fit_variables on the uniform layout runs under jax.jit, carries its held variables from one compiled call into the next, and gives the eager numbers | `test_jit_the_least_squares_oracle [uniform]` |
| ut3_ and utv_ sampling functions (values, tangents, transposes, Hessians) of the three kinds run under jax.jit, probe and apply with jets | `test_jit_the_sampling_functions [uniform, 6 functions, 3 kinds]` |
| the uniform corewise Hessians of probe, apply and entries, compiled, equal the eager numpy ones | `test_jit_plain_kind_two_holes [Hessians]` |
| the exact backend model of the three kinds, as an argument of jax.jit, compiles once across points | `test_jit_plain_kind_two_holes [exact model]` |
| the exact backend model of apply and entries derivatives, as an argument of jax.jit, compiles once across points | `test_jit_derivative_kind_two_holes [uniform]` |
| a whole gradient step on the uniform layer (model, Cauchy step, retraction), the masks closed over, compiles once while the supercores change | `test_jit_uniform_optimizer_wholestep` |
| the lift factors, the lift, its transpose, the derivatives of the inner product and the curvature members of the uniform geometry run under jax.jit with the masks closed over | `test_jit_uniform_exact_ops` |
| the exact uniform backend model compiles once across points and dampings, on both geometries, with a stack K, equal to eager; no mask among its leaves | `test_jit_uniform_exact_local_model_is_one_cache_key` |
| the exact uniform newton_cg compiles its CG once within a run and across two runs | `test_uniform_exact_newton_cg_use_jit [backend]` |
| the tied lift factors, the tied lift and its transpose, and the shared exact model run under jax.jit, once across points and dampings; newton_cg compiles its CG once and its result is tied | `test_jit_shared_uniform_exact [backend]` |
| the shared frame data, the tied gauge projection and the tied retraction in one step run under jax.jit with the masks closed over | `test_jit_uniform [tied step]` |
| the messages a piece sends run under jax.jit, are as wide as the padding, and their real slots are those of the ragged piece | `test_jit_the_outgoing_messages [uniform]` |
| ut3_probe_corewise_hessian with a traced message at each end runs under jax.jit | `test_jit_the_incoming_messages [uniform]` |
| ut3_inner_product_corewise_transpose with a traced matrix at one leg and an open one runs under jax.jit | `test_jit_uniform_boundary_arguments [ut3_inner_product_corewise_transpose]` |
| jax.grad of ut3_inner_product_corewise_transpose of numpy arrays with respect to the matrix at a leg works | `test_jit_uniform_boundary_arguments [jax.grad of ut3_inner_product_corewise_transpose]` |
| utv_gauge_residual with a traced scale runs under jax.jit | `test_jit_uniform_geometry [utv_gauge_residual with a scale]` |
| ufv_zero_point_frame and zero_base_point of a frame on jax give a frame on jax | `test_zero_point_frame_dispatch [uniform]` |
| the uniform alignment loop: numpy gives numpy, jax gives jax, use_jit converts and gives jax, with the movements of numpy | `test_uniform_aligned_augmented_frame_dispatch` |
| the uniform alignment loop compiled makes the same passes and the same frame as the eager one | `TestUniformAlignedLoopJit::test_eager_equals_jit` |
| the uniform alignment loop compiles once for a structure, whatever the values, the tolerance and the hint, and once more for another max_passes | `TestUniformAlignedLoopJit::test_compile_count` |
| the uniform alignment loop, eager on jax, compiles nothing in a second run at the same structure | `TestUniformAlignedLoopJit::test_eager_jax_compiles_nothing_twice` |
| the augmented start: numpy gives numpy, jax gives jax, eager and with use_jit, with the same movements and a frame the geometry accepts | `TestAugmentedStartSeam::test_augmented_start [uniform]` |
| the uniform augmented start with use_jit is the eager one, from a point and from the zero tensor | `TestAugmentedStartSeam::test_uniform_use_jit_runs_the_alignment_jitted` |
| timing=True compiles no other program and changes no number, on the uniform layer from an augmented start | `TestNewtonTiming::test_use_jit_uniform_padded` |
| a packed batch on jax in chunks is on jax, eager and under jit, and equals the chunks of numpy | `TestPlanUnderJit::test_chunked [uniform, 3 kinds]` |
| a fit that switches from Gauss-Newton to the exact Hessian adds at most the exact CG program, and a second one none, on the uniform manifold | `TestSwitchNewton::test_use_jit_uniform` |
| the same on the shared uniform manifold | `TestSwitchNewton::test_use_jit_shared_uniform` |
| single precision in gives single precision out with x64 on: ut3_probe_corewise_hessian, utv_probe_transpose, utv_apply with jets | `TestJetDtypeUnderX64::test_float32_in_float32_out [uniform, 3 functions]` |
| ut3_to_t3 with traced masks raises a TypeError that says to close over them | `TestTracedMaskGuard::test_traced_masks_rejected_everywhere [ut3_to_t3]` |
| ut3frame_to_t3frame with traced masks raises a TypeError that says to close over them | `TestTracedMaskGuard::test_traced_masks_rejected_everywhere [ut3frame_to_t3frame]` |
| ut3coordinates_to_t3coordinates with traced masks raises a TypeError that says to close over them | `TestTracedMaskGuard::test_traced_masks_rejected_everywhere [ut3coordinates_to_t3coordinates]` |
| ut3weights_to_t3weights with traced masks raises a TypeError that says to close over them | `TestTracedMaskGuard::test_traced_masks_rejected_everywhere [ut3weights_to_t3weights]` |
| ut3_reciprocal_weights with traced masks raises a TypeError that says to close over them | `TestTracedMaskGuard::test_traced_masks_rejected_everywhere [ut3_reciprocal_weights]` |
| ufv_apply_frame_masks runs under jax.jit with the masks closed over | `TestTracedMaskGuard::test_the_right_form_works` |
| the five functions of the weights alone run under jax.jit | `TestJitUniformWeighted::test_jit_uniform_tensor_weights [concatenate, kronecker, sqrt, reciprocal, from_ut3weights]` |
| ufv_point_cores and ufv_point_coordinates run under jax.jit | `TestJitUniformWeighted::test_jit_uniform_frame_helpers [ufv_point_cores, ufv_point_coordinates]` |
| ufv_centers_consistency_residual without the Tucker centers runs under jax.jit | `TestJitUniformWeighted::test_jit_uniform_frame_helpers [the residual of the TT centers alone]` |
| the consistency residual of the centers of the library is rounding, eager and compiled | `TestJitUniformWeighted::test_jit_uniform_frame_helpers [the value]` |
| with numbers near 1e20 in single precision a relative error of 1e-3 in one center reads 1e-3, eager and compiled | `TestJitUniformWeighted::test_jit_uniform_frame_helpers [norms near 1e20 in single precision]` |
| ut3_probe_corewise_hessian with jets is the derivative (jax.jvp) of ut3_probe_corewise_transpose | `TestCurvatureJvpOracle::test_uniform_probe_two_hole_at_jets_is_the_jvp_of_its_transpose` |
| the compiled program of the uniform engine and of the oracle has the same size at d = 3 and d = 5 | `TestTheProgramIsTheSameInD::test_the_counts_are_the_same_at_d_3_and_5 [16 cases]` |

## Notes "for the ledger" in `findings.md`

| Row | Note | What I found |
|---|---|---|
| 44 | `resize` with new ranks does not compile again | Not in this file. It is in `tests/test_ut3_rank_continuation.py::TestResize::test_traced_ranks`, already on the new package |
| 61 | `PackedVectors` under jit | Confirmed for the class: only `tests/test_packed_frontend.py`. The backend's packing under jit is here, `test_packing_runs_under_jit`, on raw arrays, and stays |
| 71 | Frames as pytrees; ranks and masks on jax | Answered in part: points and tangents cross a jit in `tests/test_ut3.py::TestJax::test_jit_of_a_tangent`, and masks on jax are the subject of `tests/test_ut3_traced_masks.py`. Flattening and rebuilding a frame is not tested in this file |
| 77 | The `TypeError` for traced masks in the converters | Confirmed. Three backend converters are here, with arrays from old objects (second table). In the frontend `to_t3` and `to_t3frame` are held by `test_what_needs_the_values_says_so`; `to_t3basepoint`, `to_t3tangent` and `to_t3cotangent` are not |
| 77 | Stacking with supercores on jax and masks on the host | Confirmed: here only, for the old classes (line 21) |
| 93, 100 | `random_orthogonal_frame(use_jax=True)` | Confirmed: no test, old or new. It runs (scratch script). There is no older test, so it has no row |
| 100 | Refusal of traced masks by the augmented frames | Answered: the backend in `test_uniform_augmented_frame_dispatch` and `test_uniform_align_augmented_frame_dispatch` here, which stay; the frontend's `augmented_base_point` in `test_what_needs_the_values_says_so` |
| 100 | `use_jit` of the two alignment loops | Answered: `TestAlignedLoopJit` and `TestUniformAlignedLoopJit` here (the second needs its arrays made another way), and `tests/test_ut3_augmented_frames.py` in the frontend |
| 100 | Saving an object held on jax | Not in this file. `tests/test_saving.py::test_to_jax` does it on the new package |

## What looks wrong in the older tests

- **A test that never runs.** `TestDispatch` defines `test_jit_boundary_arguments` twice (lines 313 and 387), and the second replaces the first. The lost one is about the ragged T3: closing vectors and open legs under jit, and `jax.grad` with respect to a closing vector. It needs another name.
- **A check that cannot fail.** `assert_jit_jax` asks that every array returned from `jax.jit` is a jax array, which is always so. What these cases really check is that nothing raises while tracing. Most compare no numbers; `tests/test_ut3_traced_masks.py` does.
- **Another.** `TestJitUniformWeighted::test_jit_svd_gauge_representations` asks that `np.asarray(m)` is a numpy array. The line after it does check the masks.
- **A line twice.** `test_dynamic_shape_dispatch` makes the same `project_ambient` check two times.
- **A stale comment.** `test_jit_uniform_weighted_gn_model` says the weight is part of the compilation key; it is a leaf of the batch, as `test_jit_ragged_local_model_parameterized_kind` says and checks.

## Not finished

Nothing: the one file of the list was read to the end. By reading, not by running: no test of the file was run.
