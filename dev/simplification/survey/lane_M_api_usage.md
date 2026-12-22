# Lane M: usage census of public members

Public members (including dunders, excluding `<locals>`): **1298**; non-dunder: **1223**; dunder (counts n/a): 75.

## Totals

By kind: function 553, method 486, property 177, staticmethod 73, classmethod 9

| module | public members |
|---|---|
| uniform_frame_variations_format.py | 125 |
| tucker_tensor_train.py | 111 |
| uniform_tucker_tensor_train.py | 103 |
| frame_variations_format.py | 100 |
| backend/optimization/geometry.py | 81 |
| manifold.py | 77 |
| uniform_manifold.py | 71 |
| backend/sampling/sampling_steps.py | 42 |
| backend/reference/sampling_definitions.py | 38 |
| fitting.py | 34 |
| backend/optimization/optimizers.py | 32 |
| backend/base/common.py | 31 |
| backend/algebra/ufv_operations.py | 24 |
| backend/algebra/sharing.py | 24 |
| shared_geometry.py | 22 |
| backend/algebra/fv_operations.py | 19 |
| backend/sampling/jets.py | 18 |
| backend/base/corewise.py | 17 |
| backend/algebra/utv_operations.py | 17 |
| backend/algebra/t3_linalg.py | 16 |
| backend/base/linalg.py | 15 |
| backend/algebra/t3_operations.py | 14 |
| backend/algebra/tv_operations.py | 14 |
| backend/sampling/sampling_variables.py | 14 |
| backend/algebra/ut3_linalg.py | 13 |
| backend/algebra/ut3_operations.py | 13 |
| backend/sampling/ut3_sampling.py | 13 |
| backend/sampling/packing.py | 13 |
| backend/algebra/t3_orthogonalization.py | 12 |
| backend/algebra/stacking.py | 12 |
| safety.py | 11 |
| backend/sampling/data_preparation.py | 11 |
| backend/optimization/regularization.py | 9 |
| backend/algebra/ranks.py | 9 |
| backend/optimization/fitting.py | 8 |
| backend/algebra/ufv_conversions.py | 8 |
| backend/sampling/apply.py | 8 |
| backend/sampling/entries.py | 8 |
| backend/sampling/probing.py | 8 |
| backend/algebra/tt_operations.py | 7 |
| backend/algebra/ut3_orthogonalization.py | 7 |
| backend/algebra/t3_conversions.py | 7 |
| backend/algebra/t3_svd.py | 6 |
| backend/algebra/ufv_masking.py | 6 |
| backend/sampling/utv_sampling.py | 6 |
| backend/algebra/uniform_padded_frames.py | 5 |
| backend/algebra/ut3_constructors.py | 5 |
| backend/algebra/ut3_conversions.py | 5 |
| optimizers.py | 4 |
| backend/algebra/padded_frames.py | 4 |
| backend/optimization/optimizer_display.py | 3 |
| backend/base/contractions.py | 3 |
| backend/algebra/t3_constructors.py | 3 |
| backend/algebra/fv_conversions.py | 3 |
| backend/algebra/ut3_svd.py | 3 |
| backend/optimization/uniform_fitting.py | 2 |
| backend/algebra/tt_orthogonalization.py | 2 |
| backend/algebra/ut3_masking.py | 2 |


Non-dunder public members with lib == 0: **237**; of these, with tests > 0 and examples == howdoi == 0: **72**; with tests == 0 as well: 43.

Backend module-level functions: 508; with lib == 0: 74.

Count columns: `lib` = code references inside the library (ast Name/Attribute nodes; imports, definitions, docstrings, comments, keyword names not counted); `lib_doc` = mentions in library strings/comments; `docs` includes `docs/howdoi/*.md` (howdoi is a subset of docs).


## Table 1: backend module-level functions with lib == 0


### referenced by tests (31)

| module | name | code | doc | lib_doc | tests | examples | docs | howdoi | same name also in |
|---|---|---|---|---|---|---|---|---|---|
| backend/optimization/optimizers.py | padded_start | 5 | 35 | 14 | 20 | 0 | 5 | 0 |  |
| backend/base/corewise.py | corewise_relerr | 1 | 0 | 1 | 18 | 1 | 6 | 6 |  |
| backend/algebra/t3_orthogonalization.py | t3_right_orthogonalize | 3 | 2 | 2 | 1 | 1 | 7 | 7 |  |
| backend/algebra/ut3_linalg.py | ut3_inner_product_corewise_transpose | 5 | 4 | 1 | 2 | 0 | 0 | 0 |  |
| backend/algebra/ut3_linalg.py | ut3_inner_product_corewise_hessian | 2 | 2 | 1 | 2 | 0 | 0 | 0 |  |
| backend/algebra/ufv_operations.py | ufv_centers_consistency_residual | 14 | 30 | 3 | 20 | 0 | 0 | 0 |  |
| backend/algebra/t3_linalg.py | t3_inner_product_corewise_hessian | 2 | 46 | 7 | 11 | 0 | 2 | 0 |  |
| backend/sampling/data_preparation.py | probe_data_block_norms | 4 | 54 | 17 | 14 | 0 | 0 | 0 |  |
| backend/sampling/data_preparation.py | apply_data_block_norms | 5 | 43 | 13 | 11 | 0 | 0 | 0 |  |
| backend/sampling/data_preparation.py | entries_data_block_norms | 3 | 36 | 9 | 6 | 0 | 0 | 0 |  |
| backend/sampling/data_preparation.py | equalizing_weight | 8 | 44 | 11 | 13 | 0 | 0 | 0 |  |
| backend/sampling/data_preparation.py | probe_rescale_direction | 9 | 75 | 11 | 17 | 0 | 1 | 0 |  |
| backend/sampling/data_preparation.py | apply_rescale_direction | 9 | 72 | 6 | 14 | 0 | 1 | 0 |  |
| backend/sampling/packing.py | form_of | 5 | 17 | 6 | 8 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | eta_tilde_top_step | 10 | 3 | 5 | 2 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | xi_gather_step | 4 | 2 | 4 | 1 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | V_scatter_step | 17 | 4 | 3 | 4 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | probe_flip_jet_axes | 9 | 38 | 15 | 6 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | apply_flip_jet_axes | 3 | 31 | 10 | 5 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | probe_jet_to_dual_jet | 4 | 95 | 15 | 22 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | apply_jet_to_dual_jet | 3 | 72 | 12 | 19 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | probe_dual_jet_to_jet | 4 | 59 | 5 | 12 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | apply_dual_jet_to_jet | 3 | 49 | 4 | 12 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | probe_derivatives_to_taylor | 4 | 68 | 15 | 10 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | apply_derivatives_to_taylor | 5 | 59 | 12 | 8 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | probe_taylor_to_derivatives | 4 | 50 | 10 | 14 | 8 | 3 | 0 |  |
| backend/sampling/jets.py | apply_taylor_to_derivatives | 5 | 38 | 11 | 12 | 8 | 2 | 0 |  |
| backend/sampling/jets.py | derivative_block_weight_to_taylor | 14 | 33 | 10 | 13 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | prepare_probe_derivative_data | 1 | 83 | 17 | 24 | 5 | 5 | 0 |  |
| backend/sampling/jets.py | prepare_apply_derivative_data | 1 | 55 | 16 | 16 | 2 | 2 | 0 |  |
| backend/sampling/jets.py | affine_jet | 35 | 73 | 64 | 106 | 22 | 8 | 0 |  |


### not referenced by tests (43)

| module | name | code | doc | lib_doc | tests | examples | docs | howdoi | same name also in |
|---|---|---|---|---|---|---|---|---|---|
| backend/base/common.py | items_are_uniform | 10 | 4 | 1 | 0 | 0 | 0 | 0 |  |
| backend/algebra/t3_svd.py | dense_tucker_svd | 18 | 74 | 3 | 0 | 2 | 14 | 14 |  |
| backend/algebra/t3_svd.py | dense_ttsvd | 21 | 77 | 2 | 0 | 4 | 18 | 18 |  |
| backend/algebra/stacking.py | basic_uniform_unstack | 3 | 2 | 1 | 0 | 0 | 0 | 0 |  |
| backend/algebra/stacking.py | basic_uniform_stack | 5 | 2 | 1 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | xi_step | 2 | 2 | 4 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | mu_step | 2 | 1 | 2 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | nu_step | 2 | 3 | 12 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | eta_step | 2 | 2 | 12 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | z_step | 2 | 1 | 4 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | xi_tilde_step | 2 | 1 | 3 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | mu_tilde_step | 4 | 1 | 3 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | nu_tilde_step | 4 | 1 | 5 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | eta_tilde_step | 4 | 1 | 5 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | V_tilde_step | 9 | 3 | 5 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | H_tilde_step | 13 | 2 | 8 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | xi_dot_step | 2 | 1 | 6 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | mu_dot_step | 6 | 2 | 4 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | nu_dot_step | 6 | 2 | 7 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | eta_dot_step | 6 | 2 | 10 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | Jp_step | 4 | 1 | 4 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | xi_tilde_dot_step | 2 | 1 | 2 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | mu_tilde_dot_step | 12 | 3 | 2 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | nu_tilde_dot_step | 12 | 3 | 2 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | eta_tilde_dot_step | 12 | 3 | 3 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | eta_tilde_dot_top_step | 20 | 2 | 2 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | V_tilde_dot_step | 9 | 2 | 2 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | H_tilde_dot_step | 37 | 2 | 2 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | eta_top_step | 8 | 3 | 6 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | eta_dot_top_step | 13 | 3 | 3 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | V_top_step | 5 | 2 | 10 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | H_readout_step | 5 | 2 | 6 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | w_one_hot_step | 6 | 7 | 2 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | identity_step | 1 | 2 | 8 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | close_step | 2 | 3 | 8 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | Jp_norm_sq_step | 2 | 4 | 2 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | w_tilde_step | 6 | 5 | 4 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | g_step | 3 | 2 | 14 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | r_step | 4 | 3 | 3 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | f_step | 4 | 2 | 3 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | r_block_sumsq_step | 5 | 3 | 2 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | start_ones | 4 | 2 | 1 | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | start_zeros | 1 | 2 | 1 | 0 | 0 | 0 | 0 |  |


## Table 2: backend module-level functions with exactly one library call site (223)

| module | name | code | call site | from frontend only | tests | examples | docs | howdoi | same name also in |
|---|---|---|---|---|---|---|---|---|---|
| backend/optimization/optimizer_display.py | format_newton_iter | 6 | t3toolbox/backend/optimization/optimizer_display.py:671 | False | 6 | 0 | 0 | 0 |  |
| backend/optimization/optimizer_display.py | make_newton_display | 60 | t3toolbox/optimizers.py:735 | True | 17 | 0 | 4 | 0 |  |
| backend/optimization/optimizers.py | gradient_descent | 48 | t3toolbox/optimizers.py:200 | True | 41 | 0 | 19 | 0 | optimizers.py |
| backend/optimization/optimizers.py | mc_sgd | 19 | t3toolbox/optimizers.py:225 | True | 29 | 1 | 20 | 0 | optimizers.py |
| backend/optimization/optimizers.py | adam | 17 | t3toolbox/optimizers.py:257 | True | 20 | 2 | 21 | 1 | optimizers.py |
| backend/optimization/optimizers.py | newton_cg | 277 | t3toolbox/optimizers.py:745 | True | 289 | 10 | 103 | 1 | optimizers.py |
| backend/optimization/geometry.py | t3_left_orthogonal_norm_sq | 3 | t3toolbox/backend/optimization/geometry.py:385 | False | 1 | 0 | 1 | 0 |  |
| backend/optimization/geometry.py | fv_base_point_tangent | 5 | t3toolbox/backend/optimization/geometry.py:392 | False | 0 | 0 | 3 | 0 |  |
| backend/optimization/geometry.py | ufv_base_point_tangent | 8 | t3toolbox/backend/optimization/geometry.py:938 | False | 0 | 0 | 2 | 0 |  |
| backend/optimization/geometry.py | t3_alias_tied_tucker_factors | 5 | t3toolbox/backend/optimization/geometry.py:610 | False | 1 | 0 | 0 | 0 |  |
| backend/optimization/uniform_fitting.py | pack_batch | 47 | t3toolbox/fitting.py:367 | True | 43 | 0 | 1 | 0 |  |
| backend/base/common.py | xappend | 13 | t3toolbox/backend/sampling/sampling_variables.py:1450 | False | 2 | 0 | 0 | 0 |  |
| backend/base/linalg.py | down_svd_pair | 8 | t3toolbox/backend/algebra/t3_orthogonalization.py:199 | False | 0 | 0 | 0 | 0 |  |
| backend/base/linalg.py | pinned_leading_columns | 15 | t3toolbox/backend/algebra/padded_frames.py:410 | False | 10 | 0 | 2 | 0 |  |
| backend/base/corewise.py | corewise_stack_scale | 9 | t3toolbox/manifold.py:562 | True | 3 | 1 | 5 | 5 |  |
| backend/base/corewise.py | corewise_err | 1 | t3toolbox/backend/base/corewise.py:391 | False | 3 | 2 | 11 | 11 |  |
| backend/base/corewise.py | corewise_logical_not | 9 | t3toolbox/backend/base/corewise.py:413 | False | 1 | 0 | 0 | 0 |  |
| backend/algebra/uniform_padded_frames.py | ufv_aligned_padded_frame | 4 | t3toolbox/uniform_frame_variations_format.py:1709 | True | 24 | 4 | 23 | 15 | uniform_frame_variations_format.py |
| backend/algebra/t3_operations.py | t3_squash_tails | 2 | t3toolbox/tucker_tensor_train.py:1144 | True | 0 | 3 | 17 | 17 |  |
| backend/algebra/t3_operations.py | t3_segment | 16 | t3toolbox/tucker_tensor_train.py:1067 | True | 0 | 2 | 10 | 10 |  |
| backend/algebra/t3_operations.py | t3_stack | 4 | t3toolbox/tucker_tensor_train.py:1454 | True | 0 | 2 | 12 | 12 |  |
| backend/algebra/t3_operations.py | t3_unstack | 4 | t3toolbox/tucker_tensor_train.py:1410 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/t3_operations.py | t3_sum | 34 | t3toolbox/tucker_tensor_train.py:2699 | True | 0 | 5 | 16 | 15 |  |
| backend/algebra/t3_operations.py | t3_weights_consistent | 15 | t3toolbox/tucker_tensor_train.py:4997 | True | 0 | 2 | 6 | 6 |  |
| backend/algebra/t3_operations.py | t3_concatenate_weights | 5 | t3toolbox/tucker_tensor_train.py:5081 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/t3_operations.py | t3_kronecker_weights | 8 | t3toolbox/tucker_tensor_train.py:5086 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/tt_operations.py | tt_zipper_tangent_right_to_left | 5 | t3toolbox/backend/algebra/t3_linalg.py:978 | False | 3 | 0 | 4 | 4 |  |
| backend/algebra/t3_constructors.py | t3_zeros | 5 | t3toolbox/tucker_tensor_train.py:1523 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/t3_constructors.py | t3_corewise_randn | 14 | t3toolbox/tucker_tensor_train.py:1621 | True | 17 | 12 | 37 | 36 |  |
| backend/algebra/t3_orthogonalization.py | t3_up_svd_tt_core | 11 | t3toolbox/tucker_tensor_train.py:3104 | True | 1 | 0 | 4 | 4 |  |
| backend/algebra/t3_orthogonalization.py | t3_orthogonalize_relative_to_tucker_core | 17 | t3toolbox/tucker_tensor_train.py:3165 | True | 1 | 1 | 5 | 5 |  |
| backend/algebra/t3_orthogonalization.py | t3_orthogonalize_relative_to_tt_core | 12 | t3toolbox/tucker_tensor_train.py:3227 | True | 1 | 1 | 5 | 5 |  |
| backend/algebra/ut3_constructors.py | ut3_zeros | 4 | t3toolbox/uniform_tucker_tensor_train.py:1359 | True | 1 | 1 | 5 | 5 |  |
| backend/algebra/ut3_constructors.py | ut3_ones | 1 | t3toolbox/uniform_tucker_tensor_train.py:1380 | True | 1 | 1 | 5 | 5 |  |
| backend/algebra/ut3_constructors.py | ut3_corewise_randn | 1 | t3toolbox/uniform_tucker_tensor_train.py:1420 | True | 0 | 11 | 36 | 36 |  |
| backend/algebra/ut3_constructors.py | ut3_save | 6 | t3toolbox/uniform_tucker_tensor_train.py:1452 | True | 0 | 1 | 11 | 11 |  |
| backend/algebra/ut3_constructors.py | ut3_load | 8 | t3toolbox/uniform_tucker_tensor_train.py:1465 | True | 0 | 1 | 7 | 7 |  |
| backend/algebra/ut3_linalg.py | ut3_scale | 5 | t3toolbox/uniform_tucker_tensor_train.py:664 | True | 0 | 2 | 10 | 10 |  |
| backend/algebra/ut3_linalg.py | ut3_add | 18 | t3toolbox/uniform_tucker_tensor_train.py:727 | True | 1 | 8 | 25 | 24 |  |
| backend/algebra/ut3_linalg.py | ut3_sum_stack | 19 | t3toolbox/uniform_tucker_tensor_train.py:740 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/ut3_linalg.py | ut3_norm_orthogonalized | 7 | t3toolbox/backend/algebra/ut3_linalg.py:210 | False | 0 | 0 | 2 | 0 |  |
| backend/algebra/ut3_linalg.py | ut3_weighted_norm | 2 | t3toolbox/uniform_tucker_tensor_train.py:1826 | True | 14 | 5 | 19 | 17 | uniform_tucker_tensor_train.py |
| backend/algebra/ut3_linalg.py | ut3_weighted_inner | 3 | t3toolbox/uniform_tucker_tensor_train.py:1845 | True | 7 | 2 | 10 | 10 | uniform_tucker_tensor_train.py |
| backend/algebra/utv_operations.py | utv_unstack_tangent_stack | 2 | t3toolbox/uniform_manifold.py:792 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/utv_operations.py | utv_stack_tangent_stack | 1 | t3toolbox/uniform_manifold.py:832 | True | 0 | 2 | 8 | 8 |  |
| backend/algebra/utv_operations.py | utv_unstack_frame_stack | 5 | t3toolbox/uniform_manifold.py:805 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/utv_operations.py | utv_stack_frame_stack | 6 | t3toolbox/uniform_manifold.py:855 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/utv_operations.py | utv_sum_tangent_stack | 12 | t3toolbox/uniform_manifold.py:740 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/utv_operations.py | utv_corewise_retract | 17 | t3toolbox/uniform_manifold.py:1245 | True | 0 | 2 | 10 | 10 |  |
| backend/algebra/utv_operations.py | utv_oblique_gauge_projection | 12 | t3toolbox/uniform_manifold.py:1041 | True | 1 | 3 | 15 | 15 |  |
| backend/algebra/utv_operations.py | utv_gauge_residual | 16 | t3toolbox/uniform_manifold.py:472 | True | 15 | 8 | 28 | 24 |  |
| backend/algebra/utv_operations.py | utv_corewise_lift | 11 | t3toolbox/backend/optimization/geometry.py:1095 | False | 14 | 0 | 0 | 0 |  |
| backend/algebra/utv_operations.py | utv_corewise_lift_transpose | 11 | t3toolbox/backend/optimization/geometry.py:1101 | False | 8 | 0 | 0 | 0 |  |
| backend/algebra/utv_operations.py | ufv_weighted_norm | 3 | t3toolbox/uniform_manifold.py:350 | True | 1 | 1 | 6 | 5 |  |
| backend/algebra/utv_operations.py | ufv_weighted_inner | 3 | t3toolbox/uniform_manifold.py:361 | True | 0 | 1 | 6 | 5 |  |
| backend/algebra/t3_svd.py | t3_rank_adjustment_sweep | 34 | t3toolbox/tucker_tensor_train.py:4808 | True | 3 | 2 | 17 | 14 |  |
| backend/algebra/t3_svd.py | t3_share_tucker_factors | 22 | t3toolbox/tucker_tensor_train.py:4605 | True | 6 | 1 | 9 | 7 |  |
| backend/algebra/t3_svd.py | dense_t3svd | 40 | t3toolbox/tucker_tensor_train.py:4916 | True | 0 | 5 | 32 | 30 |  |
| backend/algebra/ut3_orthogonalization.py | ut3_up_orthogonalize_tt_cores | 13 | t3toolbox/uniform_tucker_tensor_train.py:1118 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/ut3_orthogonalization.py | ut3_right_orthogonalize_tt_cores | 10 | t3toolbox/uniform_tucker_tensor_train.py:1126 | True | 0 | 1 | 6 | 6 |  |
| backend/algebra/stacking.py | sum_leafs_along_axes | 3 | t3toolbox/backend/algebra/stacking.py:443 | False | 0 | 0 | 0 | 0 |  |
| backend/algebra/stacking.py | tree_zip | 8 | t3toolbox/backend/algebra/stacking.py:528 | False | 3 | 0 | 1 | 0 |  |
| backend/algebra/fv_operations.py | fv_variations_from_vector | 12 | t3toolbox/frame_variations_format.py:1137 | True | 1 | 2 | 10 | 10 |  |
| backend/algebra/fv_operations.py | fv_variations_randn | 4 | t3toolbox/frame_variations_format.py:1062 | True | 14 | 7 | 23 | 21 |  |
| backend/algebra/fv_operations.py | fv_variations_unit | 9 | t3toolbox/frame_variations_format.py:1078 | True | 1 | 1 | 5 | 5 |  |
| backend/algebra/fv_operations.py | fv_frame_reverse | 6 | t3toolbox/frame_variations_format.py:697 | True | 2 | 1 | 6 | 5 |  |
| backend/algebra/fv_operations.py | fv_frame_orthogonality_residual | 18 | t3toolbox/frame_variations_format.py:300 | True | 4 | 7 | 23 | 23 |  |
| backend/algebra/fv_operations.py | fv_centers_consistency_residual | 11 | t3toolbox/backend/algebra/ufv_operations.py:436 | False | 37 | 0 | 0 | 0 |  |
| backend/algebra/fv_operations.py | fv_weights_consistent | 15 | t3toolbox/frame_variations_format.py:1555 | True | 0 | 1 | 9 | 5 |  |
| backend/algebra/fv_operations.py | fv_concatenate_weights | 3 | t3toolbox/frame_variations_format.py:1573 | True | 0 | 0 | 4 | 4 |  |
| backend/algebra/fv_operations.py | fv_kronecker_weights | 5 | t3toolbox/frame_variations_format.py:1577 | True | 0 | 0 | 4 | 4 |  |
| backend/algebra/fv_operations.py | t3weights_to_t3frameweights | 6 | t3toolbox/frame_variations_format.py:1599 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/fv_operations.py | fv_weighted_norm | 1 | t3toolbox/manifold.py:542 | True | 2 | 1 | 6 | 6 |  |
| backend/algebra/fv_operations.py | fv_weighted_inner | 2 | t3toolbox/manifold.py:553 | True | 1 | 1 | 5 | 5 |  |
| backend/algebra/t3_conversions.py | t3_from_vector | 17 | t3toolbox/tucker_tensor_train.py:1836 | True | 0 | 3 | 15 | 15 |  |
| backend/algebra/t3_conversions.py | t3_to_tensor_train | 6 | t3toolbox/tucker_tensor_train.py:1757 | True | 0 | 6 | 20 | 20 |  |
| backend/algebra/t3_conversions.py | t3_from_tensor_train | 8 | t3toolbox/tucker_tensor_train.py:1729 | True | 0 | 8 | 25 | 25 |  |
| backend/algebra/t3_conversions.py | t3_from_canonical | 11 | t3toolbox/tucker_tensor_train.py:1694 | True | 0 | 3 | 17 | 17 |  |
| backend/algebra/ufv_masking.py | ufv_frame_widths | 1 | t3toolbox/uniform_frame_variations_format.py:1708 | True | 4 | 2 | 9 | 9 |  |
| backend/algebra/ut3_svd.py | ut3_rank_adjustment_sweep | 7 | t3toolbox/uniform_tucker_tensor_train.py:1276 | True | 0 | 2 | 11 | 10 |  |
| backend/algebra/ut3_conversions.py | t3_to_ut3 | 26 | t3toolbox/uniform_tucker_tensor_train.py:585 | True | 14 | 18 | 87 | 86 |  |
| backend/algebra/ut3_conversions.py | ut3_to_dense | 5 | t3toolbox/uniform_tucker_tensor_train.py:562 | True | 18 | 65 | 122 | 121 |  |
| backend/algebra/ut3_conversions.py | t3weights_to_ut3weights | 21 | t3toolbox/uniform_tucker_tensor_train.py:1786 | True | 1 | 1 | 9 | 9 |  |
| backend/algebra/tv_operations.py | tv_to_dense | 12 | t3toolbox/manifold.py:293 | True | 30 | 31 | 63 | 57 |  |
| backend/algebra/tv_operations.py | tv_oblique_gauge_projection | 24 | t3toolbox/manifold.py:1250 | True | 4 | 3 | 18 | 17 |  |
| backend/algebra/tv_operations.py | tv_corewise_lift | 15 | t3toolbox/backend/optimization/geometry.py:531 | False | 26 | 0 | 4 | 0 |  |
| backend/algebra/tv_operations.py | tv_corewise_lift_transpose | 18 | t3toolbox/backend/optimization/geometry.py:535 | False | 14 | 0 | 2 | 0 |  |
| backend/algebra/tv_operations.py | tv_unstack_tangent_stack | 2 | t3toolbox/manifold.py:1026 | True | 1 | 1 | 6 | 5 |  |
| backend/algebra/tv_operations.py | tv_stack_tangent_stack | 1 | t3toolbox/manifold.py:1077 | True | 1 | 1 | 6 | 5 |  |
| backend/algebra/tv_operations.py | tv_unstack_frame_stack | 4 | t3toolbox/manifold.py:1042 | True | 2 | 1 | 6 | 5 |  |
| backend/algebra/tv_operations.py | tv_stack_frame_stack | 6 | t3toolbox/manifold.py:1099 | True | 2 | 1 | 6 | 5 |  |
| backend/algebra/tv_operations.py | tv_gauge_residual | 19 | t3toolbox/manifold.py:679 | True | 22 | 11 | 32 | 27 |  |
| backend/algebra/ufv_operations.py | ufv_variations_sum_stack | 15 | t3toolbox/uniform_frame_variations_format.py:909 | True | 0 | 0 | 0 | 0 |  |
| backend/algebra/ufv_operations.py | ufv_frame_reverse | 10 | t3toolbox/uniform_frame_variations_format.py:415 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/ufv_operations.py | ufv_variations_reverse | 7 | t3toolbox/uniform_frame_variations_format.py:892 | True | 0 | 1 | 6 | 5 |  |
| backend/algebra/ufv_operations.py | ufv_frame_orthogonality_residual | 16 | t3toolbox/uniform_frame_variations_format.py:230 | True | 2 | 6 | 24 | 24 |  |
| backend/algebra/ufv_operations.py | ufv_frame_consistency_residual | 1 | t3toolbox/uniform_frame_variations_format.py:312 | True | 15 | 0 | 0 | 0 |  |
| backend/algebra/ufv_operations.py | ufv_zero_point_frame | 16 | t3toolbox/backend/optimization/geometry.py:957 | False | 2 | 0 | 1 | 0 |  |
| backend/algebra/ufv_operations.py | ufv_tied_lift_factors | 8 | t3toolbox/backend/optimization/geometry.py:735 | False | 13 | 0 | 1 | 0 |  |
| backend/algebra/ufv_operations.py | ufv_weights_consistent | 20 | t3toolbox/uniform_frame_variations_format.py:1335 | True | 0 | 1 | 6 | 5 |  |
| backend/algebra/ufv_operations.py | ufv_weights_from_ut3_weights | 5 | t3toolbox/uniform_frame_variations_format.py:1371 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/ufv_operations.py | ufv_reciprocal_weights | 1 | t3toolbox/uniform_frame_variations_format.py:1342 | True | 0 | 0 | 4 | 4 |  |
| backend/algebra/ufv_operations.py | ufv_sqrt_weights | 1 | t3toolbox/uniform_frame_variations_format.py:1347 | True | 0 | 0 | 4 | 4 |  |
| backend/algebra/ufv_operations.py | ufv_concatenate_weights | 5 | t3toolbox/uniform_frame_variations_format.py:1351 | True | 0 | 0 | 4 | 4 |  |
| backend/algebra/ufv_operations.py | ufv_kronecker_weights | 8 | t3toolbox/uniform_frame_variations_format.py:1355 | True | 0 | 0 | 4 | 4 |  |
| backend/algebra/padded_frames.py | fv_aligned_padded_frame | 4 | t3toolbox/frame_variations_format.py:1908 | True | 37 | 4 | 23 | 15 | frame_variations_format.py |
| backend/algebra/sharing.py | t3_tucker_factors_shared | 1 | t3toolbox/tucker_tensor_train.py:889 | True | 6 | 4 | 9 | 8 |  |
| backend/algebra/sharing.py | fv_tied_lift_factors | 4 | t3toolbox/backend/optimization/geometry.py:233 | False | 14 | 0 | 4 | 0 |  |
| backend/algebra/sharing.py | fv_tied_variations_residual | 14 | t3toolbox/shared_geometry.py:333 | True | 6 | 3 | 12 | 11 |  |
| backend/algebra/sharing.py | ut3_tucker_factors_shared | 1 | t3toolbox/uniform_tucker_tensor_train.py:1230 | True | 3 | 5 | 10 | 9 |  |
| backend/algebra/sharing.py | ufv_tied_variations_residual | 9 | t3toolbox/shared_geometry.py:306 | True | 7 | 1 | 5 | 5 |  |
| backend/algebra/sharing.py | t3_tucker_weights_sharing_residual | 12 | t3toolbox/backend/algebra/sharing.py:1171 | False | 2 | 0 | 0 | 0 |  |
| backend/algebra/sharing.py | t3_tucker_weights_shared | 1 | t3toolbox/tucker_tensor_train.py:5032 | True | 1 | 0 | 0 | 0 |  |
| backend/algebra/sharing.py | ut3_tucker_weights_sharing_residual | 8 | t3toolbox/backend/algebra/sharing.py:1206 | False | 0 | 0 | 0 | 0 |  |
| backend/algebra/sharing.py | ut3_tucker_weights_shared | 1 | t3toolbox/uniform_tucker_tensor_train.py:1656 | True | 0 | 0 | 1 | 0 |  |
| backend/algebra/ut3_operations.py | ut3_pad_ranks | 13 | t3toolbox/backend/algebra/utv_operations.py:377 | False | 0 | 1 | 12 | 12 |  |
| backend/algebra/ut3_operations.py | ut3_unstack | 9 | t3toolbox/uniform_tucker_tensor_train.py:1282 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/ut3_operations.py | ut3_stack | 12 | t3toolbox/uniform_tucker_tensor_train.py:1306 | True | 0 | 1 | 6 | 5 |  |
| backend/algebra/ut3_operations.py | tree_depth_of_tree_over_leaf | 1 | t3toolbox/backend/algebra/ut3_operations.py:179 | False | 0 | 0 | 0 | 0 |  |
| backend/algebra/ut3_operations.py | ut3_weights_consistent | 12 | t3toolbox/uniform_tucker_tensor_train.py:1629 | True | 0 | 3 | 10 | 8 |  |
| backend/algebra/ut3_operations.py | ut3_reciprocal_weights | 1 | t3toolbox/uniform_tucker_tensor_train.py:1663 | True | 1 | 1 | 5 | 5 |  |
| backend/algebra/ut3_operations.py | ut3_sqrt_weights | 1 | t3toolbox/uniform_tucker_tensor_train.py:1668 | True | 0 | 0 | 4 | 4 |  |
| backend/algebra/ut3_operations.py | ut3_concatenate_weights | 5 | t3toolbox/uniform_tucker_tensor_train.py:1674 | True | 0 | 1 | 5 | 5 |  |
| backend/algebra/ut3_operations.py | ut3_kronecker_weights | 8 | t3toolbox/uniform_tucker_tensor_train.py:1681 | True | 0 | 1 | 6 | 5 |  |
| backend/algebra/ufv_conversions.py | t3variations_to_ut3variations | 25 | t3toolbox/uniform_frame_variations_format.py:759 | True | 5 | 2 | 10 | 10 |  |
| backend/algebra/ufv_conversions.py | t3frameweights_to_ut3frameweights | 12 | t3toolbox/uniform_frame_variations_format.py:1393 | True | 2 | 1 | 5 | 5 |  |
| backend/algebra/ranks.py | edge_condition_numbers | 3 | t3toolbox/backend/algebra/ranks.py:481 | False | 2 | 1 | 11 | 7 |  |
| backend/algebra/ranks.py | compute_continuation_ranks | 51 | t3toolbox/tucker_tensor_train.py:4724 | True | 28 | 2 | 16 | 12 |  |
| backend/algebra/ranks.py | frame_has_minimal_ranks | 12 | t3toolbox/frame_variations_format.py:438 | True | 5 | 0 | 2 | 0 |  |
| backend/algebra/t3_linalg.py | t3_sum_stack | 43 | t3toolbox/tucker_tensor_train.py:2776 | True | 2 | 1 | 5 | 5 |  |
| backend/algebra/t3_linalg.py | t3m_form_then_round | 6 | t3toolbox/tucker_tensor_train.py:2227 | True | 0 | 0 | 1 | 0 |  |
| backend/algebra/t3_linalg.py | t3m_inplace_fused | 49 | t3toolbox/tucker_tensor_train.py:2228 | True | 0 | 1 | 6 | 5 |  |
| backend/algebra/t3_linalg.py | t3m_swap | 44 | t3toolbox/tucker_tensor_train.py:2229 | True | 0 | 0 | 2 | 0 |  |
| backend/algebra/t3_linalg.py | t3_weighted_norm | 1 | t3toolbox/tucker_tensor_train.py:5156 | True | 9 | 14 | 30 | 27 | tucker_tensor_train.py |
| backend/algebra/t3_linalg.py | t3_weighted_inner | 3 | t3toolbox/tucker_tensor_train.py:5173 | True | 5 | 3 | 15 | 13 | tucker_tensor_train.py |
| backend/algebra/t3_linalg.py | t3_inner_product_corewise_transpose | 1 | t3toolbox/backend/algebra/ut3_linalg.py:356 | False | 8 | 0 | 2 | 0 |  |
| backend/sampling/utv_sampling.py | utv_probe | 4 | t3toolbox/uniform_manifold.py:590 | True | 5 | 0 | 0 | 0 |  |
| backend/sampling/utv_sampling.py | utv_apply | 4 | t3toolbox/uniform_manifold.py:617 | True | 3 | 0 | 1 | 0 |  |
| backend/sampling/utv_sampling.py | utv_entries | 4 | t3toolbox/uniform_manifold.py:642 | True | 2 | 0 | 0 | 0 |  |
| backend/sampling/utv_sampling.py | utv_probe_transpose | 5 | t3toolbox/uniform_manifold.py:692 | True | 5 | 0 | 0 | 0 |  |
| backend/sampling/utv_sampling.py | utv_apply_transpose | 5 | t3toolbox/uniform_manifold.py:713 | True | 3 | 0 | 0 | 0 |  |
| backend/sampling/utv_sampling.py | utv_entries_transpose | 5 | t3toolbox/uniform_manifold.py:731 | True | 4 | 0 | 0 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_entries | 3 | t3toolbox/uniform_tucker_tensor_train.py:806 | True | 4 | 0 | 0 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_apply | 3 | t3toolbox/uniform_tucker_tensor_train.py:846 | True | 2 | 0 | 0 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_probe | 3 | t3toolbox/uniform_tucker_tensor_train.py:891 | True | 6 | 0 | 3 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_full_sum | 6 | t3toolbox/uniform_tucker_tensor_train.py:1105 | True | 2 | 3 | 12 | 10 |  |
| backend/sampling/ut3_sampling.py | ut3_apply_corewise_tangent | 4 | t3toolbox/uniform_tucker_tensor_train.py:1037 | True | 2 | 0 | 0 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_apply_corewise_transpose | 6 | t3toolbox/uniform_tucker_tensor_train.py:938 | True | 5 | 0 | 1 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_entries_corewise_tangent | 5 | t3toolbox/uniform_tucker_tensor_train.py:1075 | True | 2 | 0 | 0 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_entries_corewise_transpose | 6 | t3toolbox/uniform_tucker_tensor_train.py:954 | True | 3 | 0 | 0 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_probe_corewise_tangent | 4 | t3toolbox/uniform_tucker_tensor_train.py:996 | True | 2 | 0 | 0 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_probe_corewise_transpose | 6 | t3toolbox/uniform_tucker_tensor_train.py:975 | True | 7 | 0 | 0 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_probe_corewise_hessian | 6 | t3toolbox/uniform_tucker_tensor_train.py:1019 | True | 8 | 0 | 0 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_apply_corewise_hessian | 6 | t3toolbox/uniform_tucker_tensor_train.py:1059 | True | 5 | 0 | 0 | 0 |  |
| backend/sampling/ut3_sampling.py | ut3_entries_corewise_hessian | 7 | t3toolbox/uniform_tucker_tensor_train.py:1095 | True | 5 | 0 | 0 | 0 |  |
| backend/sampling/apply.py | t3_apply | 3 | t3toolbox/tucker_tensor_train.py:3697 | True | 12 | 0 | 2 | 0 |  |
| backend/sampling/apply.py | tv_apply | 3 | t3toolbox/manifold.py:893 | True | 2 | 0 | 3 | 0 |  |
| backend/sampling/apply.py | tv_apply_transpose | 5 | t3toolbox/manifold.py:983 | True | 4 | 0 | 0 | 0 |  |
| backend/sampling/apply.py | t3_apply_corewise_tangent | 5 | t3toolbox/tucker_tensor_train.py:4192 | True | 0 | 0 | 0 | 0 |  |
| backend/sampling/apply.py | t3_apply_corewise_transpose | 6 | t3toolbox/tucker_tensor_train.py:4108 | True | 8 | 0 | 1 | 0 |  |
| backend/sampling/apply.py | t3_apply_corewise_hessian | 7 | t3toolbox/tucker_tensor_train.py:4271 | True | 8 | 0 | 1 | 0 |  |
| backend/sampling/apply.py | dense_apply | 2 | t3toolbox/backend/reference/sampling_definitions.py:671 | False | 43 | 8 | 1 | 0 |  |
| backend/sampling/data_preparation.py | probe_rescale_coordinates | 10 | t3toolbox/fitting.py:598 | True | 45 | 0 | 0 | 0 | fitting.py |
| backend/sampling/data_preparation.py | apply_rescale_coordinates | 10 | t3toolbox/fitting.py:673 | True | 26 | 0 | 0 | 0 | fitting.py |
| backend/sampling/data_preparation.py | t3_unscale_coordinates | 9 | t3toolbox/tucker_tensor_train.py:1241 | True | 15 | 0 | 0 | 0 |  |
| backend/sampling/data_preparation.py | ut3_unscale_coordinates | 41 | t3toolbox/uniform_tucker_tensor_train.py:652 | True | 18 | 0 | 0 | 0 |  |
| backend/sampling/packing.py | unpack_vectors | 17 | t3toolbox/uniform_tucker_tensor_train.py:239 | True | 27 | 0 | 2 | 0 |  |
| backend/sampling/packing.py | pack_index | 9 | t3toolbox/backend/optimization/uniform_fitting.py:110 | False | 28 | 0 | 6 | 0 |  |
| backend/sampling/packing.py | unpack_index | 8 | t3toolbox/fitting.py:425 | True | 8 | 0 | 0 | 0 |  |
| backend/sampling/packing.py | check_probe_data | 2 | t3toolbox/backend/optimization/fitting.py:274 | False | 10 | 0 | 0 | 0 |  |
| backend/sampling/packing.py | check_apply_data | 2 | t3toolbox/backend/optimization/fitting.py:276 | False | 4 | 0 | 0 | 0 |  |
| backend/sampling/packing.py | check_entries_data | 1 | t3toolbox/backend/optimization/fitting.py:268 | False | 4 | 0 | 0 | 0 |  |
| backend/sampling/packing.py | check_probe_full_weight | 2 | t3toolbox/backend/optimization/fitting.py:274 | False | 3 | 0 | 0 | 0 |  |
| backend/sampling/packing.py | check_apply_full_weight | 2 | t3toolbox/backend/optimization/fitting.py:276 | False | 4 | 0 | 0 | 0 |  |
| backend/sampling/packing.py | check_entries_full_weight | 1 | t3toolbox/backend/optimization/fitting.py:270 | False | 3 | 0 | 0 | 0 |  |
| backend/sampling/sampling_steps.py | start_node | 1 | t3toolbox/backend/sampling/sampling_variables.py:1488 | False | 0 | 0 | 0 | 0 |  |
| backend/sampling/sampling_variables.py | frame_shape | 4 | t3toolbox/backend/optimization/fitting.py:454 | False | 6 | 0 | 0 | 0 |  |
| backend/sampling/sampling_variables.py | computed_names | 2 | t3toolbox/backend/optimization/fitting.py:687 | False | 5 | 0 | 0 | 0 |  |
| backend/sampling/entries.py | t3_entries | 3 | t3toolbox/tucker_tensor_train.py:3601 | True | 8 | 0 | 0 | 0 |  |
| backend/sampling/entries.py | t3_entries_ambient_transpose | 12 | t3toolbox/tucker_tensor_train.py:4048 | True | 5 | 0 | 0 | 0 |  |
| backend/sampling/entries.py | tv_entries | 3 | t3toolbox/manifold.py:938 | True | 3 | 0 | 0 | 0 |  |
| backend/sampling/entries.py | tv_entries_transpose | 5 | t3toolbox/manifold.py:1010 | True | 5 | 0 | 0 | 0 |  |
| backend/sampling/entries.py | t3_entries_corewise_tangent | 5 | t3toolbox/tucker_tensor_train.py:4205 | True | 2 | 0 | 0 | 0 |  |
| backend/sampling/entries.py | t3_entries_corewise_transpose | 6 | t3toolbox/tucker_tensor_train.py:4139 | True | 5 | 0 | 0 | 0 |  |
| backend/sampling/entries.py | t3_entries_corewise_hessian | 7 | t3toolbox/tucker_tensor_train.py:4291 | True | 6 | 0 | 0 | 0 |  |
| backend/sampling/entries.py | dense_entries | 14 | t3toolbox/backend/reference/sampling_definitions.py:678 | False | 26 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | probe_data_metric | 5 | t3toolbox/backend/optimization/fitting.py:224 | False | 50 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | apply_data_metric | 4 | t3toolbox/backend/optimization/fitting.py:224 | False | 31 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | entries_data_metric | 4 | t3toolbox/backend/optimization/fitting.py:223 | False | 20 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | index_to_one_hot | 22 | t3toolbox/backend/sampling/sampling_steps.py:799 | False | 22 | 0 | 0 | 0 |  |
| backend/sampling/probing.py | t3_probe | 3 | t3toolbox/tucker_tensor_train.py:3804 | True | 18 | 0 | 10 | 0 |  |
| backend/sampling/probing.py | tv_probe | 3 | t3toolbox/manifold.py:759 | True | 6 | 0 | 2 | 0 |  |
| backend/sampling/probing.py | tv_probe_transpose | 5 | t3toolbox/manifold.py:843 | True | 3 | 0 | 1 | 0 |  |
| backend/sampling/probing.py | t3_probe_ambient_transpose | 21 | t3toolbox/tucker_tensor_train.py:3869 | True | 2 | 0 | 0 | 0 |  |
| backend/sampling/probing.py | t3_probe_corewise_tangent | 5 | t3toolbox/tucker_tensor_train.py:4181 | True | 2 | 0 | 1 | 0 |  |
| backend/sampling/probing.py | t3_probe_corewise_transpose | 6 | t3toolbox/tucker_tensor_train.py:3922 | True | 11 | 0 | 0 | 0 |  |
| backend/sampling/probing.py | t3_probe_corewise_hessian | 7 | t3toolbox/tucker_tensor_train.py:4253 | True | 6 | 0 | 0 | 0 |  |
| backend/sampling/probing.py | dense_probe | 2 | t3toolbox/backend/reference/sampling_definitions.py:670 | False | 71 | 5 | 1 | 0 |  |
| backend/reference/sampling_definitions.py | mu | 2 | t3toolbox/backend/sampling/sampling_variables.py:941 | False | 126 | 0 | 11 | 0 |  |
| backend/reference/sampling_definitions.py | nu | 2 | t3toolbox/backend/sampling/sampling_variables.py:942 | False | 60 | 0 | 6 | 0 |  |
| backend/reference/sampling_definitions.py | nu_L | 2 | t3toolbox/backend/sampling/sampling_variables.py:943 | False | 22 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | eta_D | 2 | t3toolbox/backend/sampling/sampling_variables.py:945 | False | 9 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | xi_U_dot | 3 | t3toolbox/backend/sampling/sampling_variables.py:960 | False | 6 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | mu_R_dot | 7 | t3toolbox/backend/sampling/sampling_variables.py:961 | False | 12 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | nu_L_dot | 6 | t3toolbox/backend/sampling/sampling_variables.py:964 | False | 19 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | eta_D_dot | 6 | t3toolbox/backend/sampling/sampling_variables.py:965 | False | 12 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | xi_dot | 3 | t3toolbox/backend/sampling/sampling_variables.py:962 | False | 7 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | mu_dot | 7 | t3toolbox/backend/sampling/sampling_variables.py:963 | False | 10 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | xi_tilde | 7 | t3toolbox/backend/sampling/sampling_variables.py:951 | False | 22 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | mu_tilde | 7 | t3toolbox/backend/sampling/sampling_variables.py:952 | False | 19 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | nu_tilde | 7 | t3toolbox/backend/sampling/sampling_variables.py:953 | False | 21 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | eta_tilde | 8 | t3toolbox/backend/sampling/sampling_variables.py:954 | False | 8 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | nu_L_tilde | 7 | t3toolbox/backend/sampling/sampling_variables.py:955 | False | 14 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | eta_D_tilde | 7 | t3toolbox/backend/sampling/sampling_variables.py:956 | False | 2 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | xi_tilde_dot | 8 | t3toolbox/backend/sampling/sampling_variables.py:968 | False | 10 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | mu_tilde_dot | 9 | t3toolbox/backend/sampling/sampling_variables.py:969 | False | 6 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | nu_L_tilde_dot | 9 | t3toolbox/backend/sampling/sampling_variables.py:970 | False | 7 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | eta_D_tilde_dot | 9 | t3toolbox/backend/sampling/sampling_variables.py:971 | False | 4 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | JtJp_seed | 3 | t3toolbox/backend/sampling/sampling_variables.py:975 | False | 0 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | V_tilde_dot | 4 | t3toolbox/backend/sampling/sampling_variables.py:972 | False | 7 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | H_tilde_dot | 4 | t3toolbox/backend/sampling/sampling_variables.py:973 | False | 7 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | r_block_sumsq | 10 | t3toolbox/backend/sampling/sampling_variables.py:949 | False | 5 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | Jp_norm_sq | 7 | t3toolbox/backend/sampling/sampling_variables.py:967 | False | 16 | 0 | 0 | 0 |  |


Backend functions whose only library references are from frontend (non-backend) modules, any count: 172 (see csv `lib_only_frontend`, `lib_modules`).


## Table 3: frontend members, unique name, lib == examples == howdoi == 0 (8)

| module | name | kind | code | doc | lib_doc | tests | docs |
|---|---|---|---|---|---|---|---|
| tucker_tensor_train.py | TuckerTensorTrain.get_core_shapes | staticmethod | 3 | 28 | 0 | 1 | 0 |
| tucker_tensor_train.py | TuckerTensorTrain.probe_ambient_transpose | staticmethod | 2 | 56 | 0 | 9 | 0 |
| tucker_tensor_train.py | TuckerTensorTrain.apply_ambient_transpose | staticmethod | 2 | 58 | 0 | 6 | 2 |
| tucker_tensor_train.py | TuckerTensorTrain.entries_ambient_transpose | staticmethod | 2 | 45 | 0 | 11 | 0 |
| tucker_tensor_train.py | T3Weights.from_t3svd | classmethod | 2 | 10 | 12 | 17 | 5 |
| fitting.py | LocalModel.curvature_hessian | method | 2 | 0 | 0 | 6 | 0 |
| fitting.py | LocalModel.evaluate | method | 4 | 0 | 2 | 17 | 0 |
| uniform_tucker_tensor_train.py | UT3Weights.from_ut3svd | classmethod | 22 | 15 | 5 | 11 | 3 |


## Table 4: the same, ambiguous names (28)

| module | name | kind | code | doc | lib_doc | tests | docs | ambiguous with |
|---|---|---|---|---|---|---|---|---|
| uniform_manifold.py | UT3Tangent.probe_transpose | staticmethod | 4 | 36 | 4 | 22 | 3 | T3Tangent(manifold.py) |
| uniform_manifold.py | UT3Tangent.entries_transpose | staticmethod | 4 | 4 | 3 | 21 | 3 | T3Tangent(manifold.py) |
| manifold.py | T3Tangent.probe_transpose | staticmethod | 4 | 72 | 4 | 22 | 3 | UT3Tangent(uniform_manifold.py) |
| manifold.py | T3Tangent.entries_transpose | staticmethod | 3 | 12 | 3 | 21 | 3 | UT3Tangent(uniform_manifold.py) |
| tucker_tensor_train.py | TuckerTensorTrain.unscale_coordinates | method | 2 | 55 | 4 | 17 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.probe_corewise_transpose | method | 3 | 40 | 3 | 23 | 1 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.apply_corewise_transpose | method | 3 | 47 | 2 | 20 | 4 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.entries_corewise_transpose | method | 2 | 15 | 2 | 24 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.probe_corewise_tangent | method | 3 | 31 | 2 | 7 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.apply_corewise_tangent | method | 3 | 1 | 1 | 3 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.entries_corewise_tangent | method | 3 | 1 | 1 | 8 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.probe_corewise_hessian | method | 4 | 33 | 2 | 7 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.apply_corewise_hessian | method | 4 | 2 | 2 | 5 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.entries_corewise_hessian | method | 4 | 2 | 2 | 10 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | T3Weights.has_shared_tucker_weights | method | 1 | 28 | 0 | 11 | 3 | UT3Weights(uniform_tucker_tensor_train.py) |
| uniform_frame_variations_format.py | UT3Frame.is_consistent | method | 1 | 5 | 0 | 31 | 0 | T3Frame(frame_variations_format.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.unscale_coordinates | method | 3 | 37 | 4 | 17 | 0 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.apply_corewise_transpose | method | 5 | 33 | 2 | 20 | 4 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.entries_corewise_transpose | method | 4 | 4 | 2 | 24 | 0 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.probe_corewise_transpose | method | 6 | 6 | 3 | 23 | 1 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.probe_corewise_tangent | method | 5 | 5 | 2 | 7 | 0 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.probe_corewise_hessian | method | 7 | 5 | 2 | 7 | 0 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.apply_corewise_tangent | method | 4 | 4 | 1 | 3 | 0 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.apply_corewise_hessian | method | 6 | 6 | 2 | 5 | 0 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.entries_corewise_tangent | method | 3 | 4 | 1 | 8 | 0 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.entries_corewise_hessian | method | 5 | 6 | 2 | 10 | 0 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UT3Weights.has_shared_tucker_weights | method | 1 | 20 | 0 | 11 | 3 | T3Weights(tucker_tensor_train.py) |
| frame_variations_format.py | T3Frame.is_consistent | method | 1 | 28 | 0 | 31 | 0 | UT3Frame(uniform_frame_variations_format.py) |


## Table 5: names exported in `__all__` (45)

Counted by name token in every corpus (a class or constant counts any use of the name; `lib` excludes `t3toolbox/__init__.py` re-export, which is an import / `__all__` string). Names that are defined in several modules are counted together.

| name | kind | lib | lib_doc | tests | examples | docs | howdoi |
|---|---|---|---|---|---|---|---|
| TuckerTensorTrain | class | 90 | 732 | 1174 | 358 | 1091 | 974 |
| UniformTuckerTensorTrain | class | 43 | 198 | 459 | 118 | 443 | 408 |
| PackedVectors | class | 40 | 198 | 153 | 0 | 4 | 0 |
| T3Frame | class | 47 | 124 | 70 | 12 | 192 | 142 |
| T3Variations | class | 59 | 77 | 38 | 5 | 70 | 47 |
| T3Tangent | class | 67 | 121 | 121 | 27 | 366 | 280 |
| UT3Frame | class | 48 | 121 | 80 | 4 | 100 | 83 |
| UT3Variations | class | 46 | 101 | 67 | 4 | 41 | 33 |
| UT3Tangent | class | 65 | 85 | 176 | 12 | 139 | 122 |
| t3_orthogonal_representations | function | 8 | 84 | 171 | 12 | 71 | 48 |
| ut3_orthogonal_representations | function | 8 | 23 | 59 | 9 | 62 | 49 |
| t3svd_orthogonal_representations | function | 0 | 5 | 4 | 0 | 5 | 0 |
| ut3svd_orthogonal_representations | function | 0 | 3 | 4 | 0 | 1 | 0 |
| T3Weights | class | 16 | 42 | 33 | 9 | 68 | 45 |
| UT3Weights | class | 9 | 29 | 31 | 7 | 55 | 45 |
| T3FrameWeights | class | 12 | 37 | 18 | 9 | 70 | 44 |
| UT3FrameWeights | class | 5 | 34 | 17 | 2 | 40 | 30 |
| t3_absorb_weights | function | 4 | 10 | 13 | 14 | 32 | 24 |
| ut3_absorb_weights | function | 4 | 6 | 9 | 6 | 19 | 14 |
| fv_absorb_weights | function | 5 | 5 | 3 | 4 | 22 | 15 |
| ufv_absorb_weights | function | 5 | 3 | 0 | 2 | 16 | 10 |
| t3_weighted_norm | function | 1 | 7 | 9 | 14 | 30 | 27 |
| t3_weighted_inner | function | 1 | 8 | 5 | 3 | 15 | 13 |
| ut3_weighted_norm | function | 1 | 5 | 14 | 5 | 19 | 17 |
| ut3_weighted_inner | function | 1 | 4 | 7 | 2 | 10 | 10 |
| MANIFOLD | other | 10 | 80 | 347 | 223 | 476 | 372 |
| COREWISE | other | 9 | 39 | 125 | 24 | 88 | 56 |
| UNIFORM_MANIFOLD | other | 12 | 30 | 172 | 78 | 148 | 133 |
| UNIFORM_COREWISE | other | 8 | 21 | 55 | 9 | 29 | 23 |
| shared | function | 0 | 310 | 98 | 1 | 254 | 58 |
| shared_manifold | function | 0 | 8 | 31 | 2 | 16 | 8 |
| shared_corewise | function | 0 | 5 | 13 | 1 | 13 | 8 |
| LocalModel | class | 15 | 40 | 6 | 0 | 38 | 0 |
| local_model | function | 9 | 47 | 224 | 5 | 24 | 0 |
| LeastSquaresOracle | class | 0 | 42 | 143 | 14 | 12 | 0 |
| LeastSquaresBatch | class | 17 | 123 | 211 | 19 | 24 | 0 |
| affine_jet | function | 0 | 64 | 106 | 22 | 8 | 0 |
| index_to_one_hot | function | 1 | 20 | 22 | 0 | 0 | 0 |
| gradient_descent | function | 1 | 16 | 41 | 0 | 19 | 0 |
| mc_sgd | function | 1 | 17 | 29 | 1 | 20 | 0 |
| adam | function | 1 | 19 | 20 | 2 | 21 | 1 |
| newton_cg | function | 1 | 97 | 289 | 10 | 103 | 1 |
| safety | other | 77 | 100 | 88 | 36 | 164 | 141 |
| safe | function | 0 | 102 | 4 | 5 | 107 | 55 |
| unsafe | function | 0 | 88 | 43 | 10 | 76 | 56 |


## Table 6: code <= 3 and doc >= 25 (88)

| module | name | kind | code | doc | lib | lib_doc | tests | examples | docs | howdoi | ambiguous with |
|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform_manifold.py | UT3Tangent.probe | method | 3 | 26 | 0 | 35 | 98 | 16 | 17 | 0 | T3Tangent(manifold.py);TuckerTensorTrain(tucker_tensor_train.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| manifold.py | manifold_dim | function | 1 | 52 | 6 | 3 | 8 | 28 | 40 | 32 |  |
| manifold.py | T3Tangent.absorb_weights | method | 2 | 30 | 0 | 1 | 7 | 3 | 14 | 10 | UT3Tangent(uniform_manifold.py) |
| manifold.py | T3Tangent.gauge_residual | property | 1 | 41 | 2 | 1 | 23 | 4 | 16 | 12 | UT3Tangent(uniform_manifold.py) |
| manifold.py | T3Tangent.probe | method | 2 | 52 | 0 | 35 | 98 | 16 | 17 | 0 | TuckerTensorTrain(tucker_tensor_train.py);UT3Tangent(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| manifold.py | T3Tangent.apply | method | 2 | 40 | 0 | 41 | 90 | 8 | 17 | 0 | TuckerTensorTrain(tucker_tensor_train.py);UT3Tangent(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| manifold.py | T3Tangent.entries | method | 2 | 35 | 0 | 27 | 75 | 3 | 42 | 0 | TuckerTensorTrain(tucker_tensor_train.py);UT3Tangent(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| manifold.py | T3Tangent.apply_transpose | staticmethod | 3 | 33 | 0 | 4 | 20 | 2 | 5 | 0 | UT3Tangent(uniform_manifold.py) |
| tucker_tensor_train.py | TuckerTensorTrain.stack_shape | property | 1 | 26 | 161 | 87 | 135 | 46 | 93 | 78 | CorewiseGeometryOps(backend/optimization/geometry.py);Geometry(backend/optimization/optimizers.py);ManifoldGeometryOps(backend/optimization/geometry.py);T3Frame(frame_variations_format.py);T3FrameWeights(frame_variations_format.py);T3Tangent(manifold.py);T3Variations(frame_variations_format.py);T3Weights(tucker_tensor_train.py);UT3Frame(uniform_frame_variations_format.py);UT3FrameWeights(uniform_frame_variations_format.py);UT3Tangent(uniform_manifold.py);UT3Variations(uniform_frame_variations_format.py);UT3Weights(uniform_tucker_tensor_train.py);UniformCorewiseGeometryOps(backend/optimization/geometry.py);UniformManifoldGeometryOps(backend/optimization/geometry.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.get_core_shapes | staticmethod | 3 | 28 | 0 | 0 | 1 | 0 | 0 | 0 |  |
| tucker_tensor_train.py | TuckerTensorTrain.get_minimal_ranks | staticmethod | 1 | 39 | 4 | 4 | 5 | 3 | 14 | 11 |  |
| tucker_tensor_train.py | TuckerTensorTrain.has_minimal_ranks | property | 1 | 29 | 5 | 18 | 39 | 17 | 41 | 38 | T3Frame(frame_variations_format.py);T3Tangent(manifold.py);UT3Frame(uniform_frame_variations_format.py);UT3Tangent(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.is_left_orthogonal | method | 1 | 31 | 0 | 2 | 20 | 14 | 22 | 22 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.to_dense | method | 3 | 63 | 6 | 205 | 788 | 446 | 531 | 484 | T3Frame(frame_variations_format.py);T3Tangent(manifold.py);UT3Frame(uniform_frame_variations_format.py);UT3Tangent(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.segment | method | 1 | 35 | 0 | 1 | 8 | 15 | 21 | 21 |  |
| tucker_tensor_train.py | TuckerTensorTrain.concatenate | staticmethod | 1 | 38 | 162 | 7 | 68 | 22 | 43 | 40 | T3FrameWeights(frame_variations_format.py);T3Weights(tucker_tensor_train.py);UT3FrameWeights(uniform_frame_variations_format.py);UT3Weights(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.squash_tails | method | 1 | 28 | 0 | 0 | 6 | 10 | 39 | 39 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.reverse | method | 3 | 30 | 4 | 0 | 34 | 9 | 50 | 50 | T3Frame(frame_variations_format.py);T3FrameWeights(frame_variations_format.py);T3Tangent(manifold.py);T3Variations(frame_variations_format.py);T3Weights(tucker_tensor_train.py);UT3Frame(uniform_frame_variations_format.py);UT3Tangent(uniform_manifold.py);UT3Variations(uniform_frame_variations_format.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.unscale_coordinates | method | 2 | 55 | 0 | 4 | 17 | 0 | 0 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.ones | staticmethod | 3 | 36 | 59 | 193 | 525 | 2 | 16 | 8 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.randn | staticmethod | 3 | 40 | 22 | 520 | 1379 | 426 | 618 | 558 | CorewiseGeometry(manifold.py);ManifoldGeometry(manifold.py);SharedGeometry(shared_geometry.py);T3Variations(frame_variations_format.py);UT3Variations(uniform_frame_variations_format.py);UniformCorewiseGeometry(uniform_manifold.py);UniformManifoldGeometry(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.from_tensor_train | staticmethod | 1 | 29 | 0 | 1 | 1 | 11 | 23 | 23 |  |
| tucker_tensor_train.py | TuckerTensorTrain.from_vector | staticmethod | 3 | 38 | 1 | 2 | 7 | 14 | 29 | 29 | T3Tangent(manifold.py);T3Variations(frame_variations_format.py) |
| tucker_tensor_train.py | TuckerTensorTrain.save | method | 1 | 38 | 0 | 2 | 6 | 12 | 52 | 52 | T3Frame(frame_variations_format.py);T3Tangent(manifold.py);T3Variations(frame_variations_format.py);UT3Frame(uniform_frame_variations_format.py);UT3Variations(uniform_frame_variations_format.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.load | staticmethod | 3 | 45 | 1 | 5 | 10 | 14 | 37 | 37 | T3Frame(frame_variations_format.py);T3Tangent(manifold.py);T3Variations(frame_variations_format.py);UT3Frame(uniform_frame_variations_format.py);UT3Variations(uniform_frame_variations_format.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.norm | method | 3 | 54 | 12 | 119 | 385 | 246 | 292 | 250 | CorewiseGeometry(manifold.py);ManifoldGeometry(manifold.py);SharedGeometry(shared_geometry.py);UniformCorewiseGeometry(uniform_manifold.py);UniformManifoldGeometry(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.sum_stack | method | 1 | 68 | 0 | 2 | 19 | 5 | 14 | 13 | T3Variations(frame_variations_format.py);UT3Variations(uniform_frame_variations_format.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.sum_stack_corewise | method | 1 | 41 | 0 | 2 | 1 | 1 | 3 | 3 |  |
| tucker_tensor_train.py | TuckerTensorTrain.orthogonalize_relative_to_tucker_core | method | 3 | 50 | 0 | 1 | 1 | 3 | 8 | 8 |  |
| tucker_tensor_train.py | TuckerTensorTrain.orthogonalize_relative_to_tt_core | method | 3 | 54 | 0 | 1 | 1 | 8 | 13 | 13 |  |
| tucker_tensor_train.py | TuckerTensorTrain.down_orthogonalize_tucker_cores | method | 1 | 43 | 0 | 4 | 7 | 12 | 19 | 19 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.up_orthogonalize_tt_cores | method | 3 | 43 | 0 | 3 | 1 | 1 | 6 | 6 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.entries | method | 2 | 137 | 0 | 27 | 75 | 3 | 42 | 0 | T3Tangent(manifold.py);UT3Tangent(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.apply | method | 2 | 88 | 0 | 41 | 90 | 8 | 17 | 0 | T3Tangent(manifold.py);UT3Tangent(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.probe | method | 2 | 99 | 0 | 35 | 98 | 16 | 17 | 0 | T3Tangent(manifold.py);UT3Tangent(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.probe_ambient_transpose | staticmethod | 2 | 56 | 0 | 0 | 9 | 0 | 0 | 0 |  |
| tucker_tensor_train.py | TuckerTensorTrain.probe_corewise_transpose | method | 3 | 40 | 0 | 3 | 23 | 0 | 1 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.apply_ambient_transpose | staticmethod | 2 | 58 | 0 | 0 | 6 | 0 | 2 | 0 |  |
| tucker_tensor_train.py | TuckerTensorTrain.entries_ambient_transpose | staticmethod | 2 | 45 | 0 | 0 | 11 | 0 | 0 | 0 |  |
| tucker_tensor_train.py | TuckerTensorTrain.apply_corewise_transpose | method | 3 | 47 | 0 | 2 | 20 | 0 | 4 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | TuckerTensorTrain.probe_corewise_tangent | method | 3 | 31 | 0 | 2 | 7 | 0 | 0 | 0 | UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| tucker_tensor_train.py | T3Weights.has_shared_tucker_weights | method | 1 | 28 | 0 | 0 | 11 | 0 | 3 | 0 | UT3Weights(uniform_tucker_tensor_train.py) |
| fitting.py | apply_rescale_coordinates | function | 3 | 60 | 1 | 21 | 26 | 0 | 0 | 0 | backend/sampling/data_preparation.py |
| uniform_frame_variations_format.py | UT3Frame.padded | staticmethod | 3 | 26 | 0 | 10 | 23 | 5 | 40 | 31 | T3Frame(frame_variations_format.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.unscale_coordinates | method | 3 | 37 | 0 | 4 | 17 | 0 | 0 | 0 | TuckerTensorTrain(tucker_tensor_train.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.entries | method | 2 | 40 | 0 | 27 | 75 | 3 | 42 | 0 | T3Tangent(manifold.py);TuckerTensorTrain(tucker_tensor_train.py);UT3Tangent(uniform_manifold.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.apply | method | 2 | 31 | 0 | 41 | 90 | 8 | 17 | 0 | T3Tangent(manifold.py);TuckerTensorTrain(tucker_tensor_train.py);UT3Tangent(uniform_manifold.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.probe | method | 2 | 36 | 0 | 35 | 98 | 16 | 17 | 0 | T3Tangent(manifold.py);TuckerTensorTrain(tucker_tensor_train.py);UT3Tangent(uniform_manifold.py) |
| uniform_tucker_tensor_train.py | UniformTuckerTensorTrain.randn | staticmethod | 2 | 30 | 22 | 520 | 1379 | 426 | 618 | 558 | CorewiseGeometry(manifold.py);ManifoldGeometry(manifold.py);SharedGeometry(shared_geometry.py);T3Variations(frame_variations_format.py);TuckerTensorTrain(tucker_tensor_train.py);UT3Variations(uniform_frame_variations_format.py);UniformCorewiseGeometry(uniform_manifold.py);UniformManifoldGeometry(uniform_manifold.py) |
| frame_variations_format.py | T3Frame.padded | staticmethod | 2 | 37 | 0 | 10 | 23 | 5 | 40 | 31 | UT3Frame(uniform_frame_variations_format.py) |
| frame_variations_format.py | T3Frame.is_orthogonal | method | 1 | 38 | 11 | 13 | 37 | 25 | 44 | 40 | T3Tangent(manifold.py);UT3Frame(uniform_frame_variations_format.py);UT3Tangent(uniform_manifold.py) |
| frame_variations_format.py | T3Frame.has_minimal_ranks | property | 2 | 35 | 5 | 18 | 39 | 17 | 41 | 38 | T3Tangent(manifold.py);TuckerTensorTrain(tucker_tensor_train.py);UT3Frame(uniform_frame_variations_format.py);UT3Tangent(uniform_manifold.py);UniformTuckerTensorTrain(uniform_tucker_tensor_train.py) |
| frame_variations_format.py | T3Frame.has_numerically_minimal_ranks | method | 1 | 25 | 3 | 0 | 11 | 1 | 11 | 9 | T3Tangent(manifold.py);TuckerTensorTrain(tucker_tensor_train.py);UT3Frame(uniform_frame_variations_format.py);UT3Tangent(uniform_manifold.py) |
| frame_variations_format.py | T3Frame.is_consistent | method | 1 | 28 | 0 | 0 | 31 | 0 | 0 | 0 | UT3Frame(uniform_frame_variations_format.py) |
| frame_variations_format.py | t3svd_orthogonal_representations | function | 3 | 26 | 0 | 5 | 4 | 0 | 5 | 0 |  |
| backend/optimization/optimizers.py | local_model | function | 2 | 57 | 9 | 47 | 224 | 5 | 24 | 0 | fitting.py |
| backend/base/common.py | prefix_mask | function | 1 | 25 | 68 | 5 | 1 | 0 | 6 | 0 |  |
| backend/algebra/ut3_linalg.py | ut3_inner_product_corewise_hessian_from_sweep | function | 3 | 40 | 2 | 6 | 1 | 0 | 1 | 0 |  |
| backend/algebra/ufv_operations.py | ufv_frame_consistency_residual | function | 1 | 28 | 1 | 3 | 15 | 0 | 0 | 0 |  |
| backend/algebra/t3_linalg.py | t3_inner_product_corewise_transpose | function | 1 | 27 | 1 | 9 | 8 | 0 | 2 | 0 |  |
| backend/algebra/t3_linalg.py | t3_inner_product_corewise_hessian | function | 2 | 46 | 0 | 7 | 11 | 0 | 2 | 0 |  |
| backend/sampling/apply.py | dense_apply | function | 2 | 104 | 1 | 18 | 43 | 8 | 1 | 0 |  |
| backend/sampling/data_preparation.py | entries_data_block_norms | function | 3 | 36 | 0 | 9 | 6 | 0 | 0 | 0 |  |
| backend/sampling/packing.py | check_probe_data | function | 2 | 36 | 1 | 8 | 10 | 0 | 0 | 0 |  |
| backend/sampling/sampling_variables.py | computed_names | function | 2 | 45 | 1 | 3 | 5 | 0 | 0 | 0 |  |
| backend/sampling/entries.py | t3_entries | function | 3 | 33 | 1 | 11 | 8 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | apply_flip_jet_axes | function | 3 | 31 | 0 | 10 | 5 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | apply_jet_to_dual_jet | function | 3 | 72 | 0 | 12 | 19 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | apply_dual_jet_to_jet | function | 3 | 49 | 0 | 4 | 12 | 0 | 0 | 0 |  |
| backend/sampling/jets.py | prepare_probe_derivative_data | function | 1 | 83 | 0 | 17 | 24 | 5 | 5 | 0 |  |
| backend/sampling/jets.py | prepare_apply_derivative_data | function | 1 | 55 | 0 | 16 | 16 | 2 | 2 | 0 |  |
| backend/sampling/probing.py | dense_probe | function | 2 | 139 | 1 | 24 | 71 | 5 | 1 | 0 |  |
| backend/reference/sampling_definitions.py | w | function | 2 | 52 | 156 | 222 | 581 | 234 | 285 | 218 |  |
| backend/reference/sampling_definitions.py | w_tilde | function | 2 | 65 | 20 | 100 | 30 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | xi | function | 2 | 29 | 13 | 232 | 77 | 0 | 12 | 1 |  |
| backend/reference/sampling_definitions.py | mu | function | 2 | 68 | 1 | 218 | 126 | 0 | 11 | 0 |  |
| backend/reference/sampling_definitions.py | nu | function | 2 | 31 | 1 | 126 | 60 | 0 | 6 | 0 |  |
| backend/reference/sampling_definitions.py | nu_L | function | 2 | 30 | 1 | 77 | 22 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | eta_D | function | 2 | 33 | 1 | 26 | 9 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | xi_U_dot | function | 3 | 31 | 1 | 33 | 6 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | xi_dot | function | 3 | 31 | 1 | 47 | 7 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | z | function | 2 | 79 | 61 | 644 | 713 | 194 | 204 | 166 |  |
| backend/reference/sampling_definitions.py | r | function | 2 | 28 | 314 | 854 | 909 | 176 | 397 | 264 |  |
| backend/reference/sampling_definitions.py | Jp | function | 2 | 44 | 29 | 165 | 99 | 0 | 1 | 0 |  |
| backend/reference/sampling_definitions.py | g | function | 3 | 42 | 122 | 315 | 518 | 139 | 275 | 151 |  |
| backend/reference/sampling_definitions.py | JtJp_seed | function | 3 | 35 | 1 | 50 | 0 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | V_tilde | function | 3 | 36 | 14 | 65 | 12 | 0 | 0 | 0 |  |
| backend/reference/sampling_definitions.py | H_tilde | function | 3 | 40 | 12 | 60 | 12 | 0 | 0 | 0 |  |

## Spot checks (ten rows, by hand with grep -rnw / grep '\.name')

| member | script | grep | match |
|---|---|---|---|
| `sampling_steps.nu_dot_step` | lib 0, tests 0 | no code reference; named only in `Rule(...)` strings and tables (so `lib_doc` > 0) | yes, but see limit 1: it IS used, by string name |
| `ufv_operations.ufv_sqrt_weights` | lib 1 | one call, `uniform_frame_variations_format.py:1347` | yes |
| `linalg.pad_or_truncate` | lib 6 | 6 call sites (tt_operations, t3_operations, geometry x2, padded_frames, uniform_padded_frames) | yes |
| `ufv_frame_orthogonality_residual` | lib 1, tests 2, examples 6 | 1 call (`uniform_frame_variations_format.py:230`), tests 2, examples 6 | yes |
| `T3Tangent.entries_transpose` | lib 0, tests 21 | no `.entries_transpose` call in lib code (only the string `'UT3Tangent.entries_transpose'` and a `utv_entries_transpose` call, a different name); tests grep gives 22 lines | lib yes; tests off by one (a mention inside a string or a multi-line site) |
| `UT3Tangent.frame_stack_shape` | lib 6 | 8 lines with `.frame_stack_shape` in lib (includes docstring/string mentions) | yes (code subset) |
| `fitting.probe_rescale_coordinates` | lib 1, tests 45 | name is shared with the backend function of the same name (flagged in `ambiguous_with`); tests grep 74 lines include both and string uses | consistent given the collision; counts are per name, not per module |
| `reference.sampling_definitions.JtJp_seed` | lib 1 | name occurs as a keyword argument `JtJp_seed=` and as an attribute of held variables, unrelated to the reference function | MISMATCH in meaning (name collision with a variable); count is real but not a use of the function |
| `reference.sampling_definitions.nu` | lib 1, tests 60 | `nu` is a very common variable name | MISMATCH in meaning (short common identifier; counts meaningless) |
| `UT3Weights.allclose` | lib 4, tests 334 | `.allclose` is also `np.allclose`/`jnp.allclose` | MISMATCH in meaning (ambiguity with numpy; counts meaningless) |

Result: 7 of 10 counts matched what grep finds; 3 are exact as counts but not meaningful because the name collides with a variable or numpy function.

## Limits of the method

1. **String-named references are invisible to `lib`.** The sampling engine (`sampling_variables`, `sampling_steps`) refers to step functions by their name in `Rule(...)` strings and tables. Those are counted only in `lib_doc`. Many `lib == 0` rows in `backend/sampling` are therefore in use. Note `lib_doc` is not a clean signal: it also counts the name in the module's own `__all__` list (all 74 Table 1 functions have `lib_doc` > 0 for that reason), so a string-named use cannot be told from an `__all__` entry without reading. 41 of the 74 Table 1 functions are in `sampling_steps.py`. The same holds for any name looked up with `getattr` or from a dict of strings.
2. **Over-count by name collision.** Counts are per name, not per definition. Short or common names (`nu`, `allclose`, `shape`, `norm`, `data`, `to_dense`, ...) count unrelated uses (local variables, numpy functions, other classes). For module-level functions, `ambiguous_with` lists other modules defining a function with the same name; for members, the other classes defining the same member name. Where it is non-empty the counts are an upper bound.
3. **Under-count: aliasing and star imports** (`from m import foo as bar`, `import m as mm; mm.foo` is fine, but `bar(...)` is not). Imports themselves are not counted as references.
4. **Method calls on class-level access** (`Cls.meth(x)`) are counted (attribute); calls through `getattr`/`functools.partial` strings are not. Methods referenced bare inside the class body are not counted.
5. **Self-references**: recursion and uses inside the defining module are in `lib` (see `lib_self` and `lib_modules` columns); `lib_modules` includes the defining module if it references itself.
6. **Corpora**: `lib`, `tests`, `examples` count ast Name/Attribute nodes only (not strings, comments, keyword names, or function parameter names). `lib_doc`, `docs`, `howdoi` are plain-text word matches (`\bname\b` for functions, `\.name` for members), so a prose word equal to a function name (`norm`, `rank`, `scale`) is counted. `docs` includes `docs/howdoi/*.md` (howdoi is a subset); `docs/_build` is excluded; rst autodoc directives count as docs mentions. Each def's own docstring is not counted as a mention of itself, but other docstrings (including a twin's) are.
7. `tests` and `examples` count all uses incl. setup code; a test using a function as a helper counts like a test of it. `dev/` other than `dry_port_t3polynomial` and `paper_experiments/` are not in any corpus.
8. Nested classes are assigned by the immediately enclosing class name only. Dunder members have `n/a` counts and are excluded from tables.
9. The `kind` of a member comes from the decorators in `functions.csv` (cached_property is `property`).
