# U25: audit of what steps 1, 2 and 3 built

Code, tests and docs at commit `b0d2f211b` (the later commits touch only `dev/`), against `STATEMENT.md`, `PLAN.html` and
the notes of `BUILD.md`. Nothing was changed.

**The principle used where the statement and it differ** (the maintainer, 2026-12-26; the statement is being rebuilt on it):

- *Backend.* A function assumes the masks are already applied and the real slots fit. The backend offers tools to apply masks and to
  check the fit. A function takes masks only where its computation needs to know which slots are real.
- *Frontend.* A function takes the masks wherever masking is meaningful, applies them, and checks the fit.
- Reading the mode axis through `shape` is not masking: the shape is part of the supercores.

**In short.** The functions of the supercores built for the algebra agree with the plan. No wrong number was found except where two things
meet unchecked (1, 2). Most of the rest is of three kinds: backend functions that mask or compare for their caller, mostly older than the unit
(3 to 9); promises, code and tests about what is in junk slots (10 to 13); and text left behind by earlier states (14 to 22).

How sure: **run** (a snippet, a test file, or a change made in a scratch copy), **read** (the code or text), **inferred**.

## Findings

| # | Rule | Where | What is there | What the plan says | Kind | Sure | What I would do, size |
|---|---|---|---|---|---|---|---|
| 1 | F1 | `fitting.local_model(base_point=)`, through `fitting.check_given_base_point` (frontend) | The given base point and the point are compared as tensors closed with ones, so legs with other real slots pass. A point with its left leg in slot 1 was accepted with a base point that has it in slot 0. | The same slots must be real in both | deviation in behaviour; known and decided (`PLAN.html`, section 5) | run | Compare `left[0]`, `right[d]` with the point's end masks. Small |
| 2 | B2 | `sampling_variables.uniform_index`, so `entries` and its derivatives on both frontend classes | A jax index past a mode size, concrete or traced, returns 0 with no error. A numpy one raises. | "Raised in every mode, under `jit` too" | deviation; the rule asks for what a traced value cannot give (issue 13) | run | Correct the rule; decide whether a concrete jax index is checked. Small |
| 3 | F3, principle | Legs compared inside the backend: `ut3_masking._join_bond_masks`, called by `ut3_concatenate_masks` and `ufv_concatenate` (so also `utv_concatenate`); `utv_project_ut3_onto_tangent_space` (so also the frontend's `project_ambient` and `transport`); `ufv_augmented_centers` | Each calls `ut3_require_same_slots` and raises | The backend compares nothing; the frontend does, with the backend's tool | backend comparison to move; all built in step 2 | read | Move to `concatenate` (T3, frame, base point, tangent, cotangent), `project_ambient`, `transport`, `at_augmented_frame`. Medium, step 4 |
| 4 | F3, G4, principle | `ut3_linalg._masked_to_meet` | Compares two open legs, masks both operands, brings them to one width. Called by `UniformTuckerTensorTrain.inner` and `.allclose`, by `experimental/weights_backend.ut3_weighted_inner`, and by `tests/_masking_caller.py` | That is the frontend's work, whole | backend comparison to move, and backend masks its inputs; built in step 3; missing from issue 1 | read | Move to the frontend; the experimental backend then masks for itself or takes masked data. Small |
| 5 | principle | The table "Backend functions that mask their inputs", group A | About 30 functions mask what they are given although the computation does not need the masks | They assume it is done | backend masks its inputs | read | Mostly step 3's remaining part "frames and tangents", and step 4. Large |
| 6 | principle, G3 | The same table, group B | About 15 functions that do need the masks also apply them to their input | They take the masks and assume masked input | backend masks its inputs | read | Step 4, as each is converted. Decide first (question 1). Medium |
| 7 | F3 | The table "Backend functions that refuse on mask values" | Counts, widths and groups are compared and refused | The caller with concrete masks does it (F4) | backend comparison to move | read | Step 4. Medium |
| 8 | F3 | The type matcher (`type_patterns._bind_masks`) in the six backend functions `ut3_absorb_weights`, `ut3_weighted_norm`, `ut3_weighted_inner`, `ufv_absorb_weights`, `ufv_weighted_norm`, `ufv_weighted_inner` | Two arguments under one mask letter are compared value by value. No backend function outside `experimental/` has two such arguments. | As 3 | backend comparison, by signature (issue 15) | run (a sweep of the signatures) | With step 4's decision on the type language. Small |
| 9 | E8 | `ut3_masking.ut3_boundary_vector`, called by `ut3_operations._two_block_boundaries` (`ut3_pushforward_boundaries`, `utv_to_ut3_boundaries`), `ufv_squash_tails`, `utv_squash_tails` | A closing vector is multiplied by an end mask. The two companion functions take masks only for this, and promise vectors "zero at slots that are not real" | A closing vector is a plain array with no mask; ones are ones | deviation in form; the companions were built in step 2 | read | `(a, 0)` and `(0, b)` need widths only. With the remaining part "the chain of a tangent". Small |
| 10 | C1, C3 | Junk of a **result** set to zero: `utv_to_ut3` (its second `_select_real_slots`); `ut3_constructors._ut3_constant`; `utv_corewise_lift`, `utv_corewise_lift_transpose` and `sharing.ufv_share_tucker_coordinates` on the way out; `ufv_zero_point_frame`; `ufv_compact_frame`; `ut3_corewise_from_t3`; `UniformCorewiseGeometryOps.riesz`; `_uniform_additive_retraction`; `UniformManifoldGeometryOps.tangential_curvature` and `fit_variables` on the way out; the frontend's `_cotangent`, the frame's transposes, and `randn` with its option `zero_padding=` | Code whose purpose is to zero junk. Without the first, 241 tests pass; without the second, 78 pass | "No function promises zeros"; the reader masks | deviation in behaviour (mostly older) | run for `utv_to_ut3`, `_ut3_constant`, the lift; read for the rest | Remove as each is converted, but see question 1: under the principle somebody has to mask before the next backend call. `zero_padding=` goes in step 7. Medium |
| 11 | C3 | Docstrings: `ut3svd` and `UniformTuckerTensorTrain.t3svd` ("the singular values are zero off the masks"); `utv_corewise_lift` ("its padding is exactly zero"); `ufv_zero_point_frame` ("the padding is zero"); `ufv_lift_factors` ("exactly zero", with a doctest that shows it) and `ufv_tied_lift_factors`; `ut3_corewise_from_t3` ("the padding zero"); `t3coordinates_to_ut3coordinates` ("zeros elsewhere"); `ufv_share_tucker_coordinates` ("masked-clean"); the two `..._boundaries`; `down_orthogonalize_tucker_supercores` ("canonical clean-padding form"); `UniformTuckerTensorTrain.to_dense` and `docs/boundary_legs.md` (an open leg is "zero" at slots that are not real, with a doctest); `ManifoldGeometry.randn`, `CorewiseGeometry.randn`. How-do-I: `orthogonalize.md` ("its padding is zero"; the spectrum "followed by zeros"). `CHANGELOG.md`: singular values "zero past the ranks", an open leg "zero" | Promises of zeros | No promise | stale text | read | Delete the clauses. The open leg of a dense array is worth a decision: with masked supercores the zeros are a fact of the arithmetic, not of the function. Small |
| 12 | C1, C2 | `docs/uniform_equivalence_contract.md` ("**The fill must be finite**", "Zeros are the robust fill"); `docs/glossary.md`, "real slot / padding" ("must be finite"); `tests/test_jets.py` (a class docstring and row C4: "whose padding must be finite", words of a refusal that the library no longer gives); `docs/contributor/weighted_internals.md` and `docs/weighting.md` (a weight's padding is kept finite) | A requirement on junk | Nothing is required of junk | stale text (weights: step 7) | read | Say that nan or inf there is the caller's. Small |
| 13 | C2, C3 | The table "Tests that assert what is in junk slots" | About 20 tests or helpers require zeros. When the frontend's cotangents are not masked on the way out, 126 failures appear in three files, though the real entries are the same | "The only thing tests check" is that finite junk does not reach a real output | test of a retired behaviour | run and read | Compare real entries, or read through the masks. Best before step 4, which will otherwise be held to the zeros. Medium |
| 14 | A1, B5, G1 | `CHANGELOG.md`, "Unreleased" | (a) "`inner` and `allclose` with an open leg, **the backend's inner products and their derivatives**" raise on legs that do not fit; further on, "nothing compares the real slots of the two legs any more". (b) A sampling call "compiles again ... on the uniform layout also one with new masks"; further on, a rank change "no longer compiles the engine's program again". (c) "The engine refuses a uniform frame whose stores and masks have different padded widths", and "the masks of a uniform frame given to the sampling engine are numpy": the engine takes no masks. (d) The signature paragraphs of step 3 are a sequence of "and also", and the sampling one will change again | One account of what is released | contradictory entries across the steps | read | Rewrite as one entry at the end of step 3; fix (a) now. Small |
| 15 | A1, A2 | `docs/uniform_backend_jit_recipe.md` and `docs/contributor/uniform_pytree_composition.md` | "Supercore-only operations take `.data[:2]`" | They take `(tucker_supercore, tt_supercore, shape)`, `.data[:3]` | stale text, since `b0d2f211b` | read | Small |
| 16 | principle, G1 | `docs/contributor/weighted_internals.md` (the plain norm and inner product "mask their own inputs"); `uniform_internals.md` ("mask on entry"); `uniform_polymorphism.md` (a uniform twin "takes or returns `.data` with masks: masks the input"; "an operation that neither reads masks nor produces them has no twin"); `testing_strategy.md` ("`utv_to_ut3` does not mask its inputs", "the phantom boundary in `utv_to_ut3`"); `glossary.md`, "mask-once"; docstring of `ut3_apply_masks` ("every mask-using op masks on entry"); the module comment of `ut3_orthogonalization` ("each function re-masks on entry"); `ut3_pushforward` ("the padding is don't-care, as everywhere on this layer"); `ufv_centers_consistency_residual`, `utv_corewise_inner`, `utv_gauge_residual`, `ut3_sharing_residual`, `ufv_tied_coordinates_residual` (junk is ignored) | The backend described as masking for its caller | The frontend's promise, not the backend's | stale text; the first is false now, the others are true of the code until 5 and 6 are done | read | `weighted_internals.md` and `testing_strategy.md` now; the rest with the code. Small, then medium |
| 17 | E4 | `docs/user_guide.rst` ("`+` ... produces gappy masks"); `docs/contributor/uniform_rank_masks_rationale.md` ("gappy after `+`"); docstring of `UT3Masks` ("after `+` they are gappy"); docstring and comment of `ut3_to_t3`; `tests/test_boundary_arguments_ut3.py` ("gaps come from `+`"); `docs/howdoi/ragged_uniform.md` lists `UniformTuckerTensorTrain.__add__` among the functions to use | A uniform `+`, which is refused | Only `direct_sum` | stale text | read | Small |
| 18 | J2 | `docs/uniform_equivalence_contract.md` ("the governing correctness principle", "no new semantics"), `user_guide.rst`, `testing_strategy.md`, `howdoi/ragged_uniform.md`, `glossary.md`, module docstring of `ut3_conversions`, and the project guide | The uniform layer defined as a faster ragged layer | Defined in its own right; the equality is a kind of test | stale text | read | A rewrite of one page and a sentence in the others. Step 8. Medium |
| 19 | leftover | `ufv_conversions.t3frame_to_ut3frame`, `t3coordinates_to_ut3coordinates` | The default left width also covers the right basis at bond `d`, "as a uniform frame must for the sampling engine", with a pointer to a section "Masking on the uniform layout" that no longer exists. The engine lost that need in `30fff3647` (its test runs at the narrower width too). `uniform_tangent_vectors._packed_frame` already packs without it, so `from_t3frame` and `from_t3tangent` can choose different widths | One left width, that of the left ranks | leftover | read | Remove the special case and the text; adapt `test_the_default_widths_hold_the_right_basis_at_bond_d`. Small |
| 20 | leftover | `ut3_operations.ut3_leaf_structure`: public, no caller, no test. `ut3_to_dense` and `ut3_squash_tails` build a mask of ones (`every_slot`) only to call `ut3_boundary_vector`. `fit_variables` masks a probe's full weight: with that line removed, `test_sampling_uniform.py`, `test_engine_data_space.py` and `test_block_sums.py` all pass, since the weight only multiplies masked numbers | Code that serves a design since changed | | leftover | run (the weight), read | Small. The weight goes with `_masked_data` in the sampling part |
| 21 | names | `UniformTuckerTensorTrain.inner` names itself `ut3_inner_product` when it refuses two legs, and `docs/boundary_legs.md` shows it; that function no longer compares. `ut3_norm`, `ut3_inner`, `ut3_even_out` and the derivatives refuse a mode size above `N` under the name of a private helper, `_read_through_shape` | An error that names the wrong function | | leftover | run | Pass `who`. Small |
| 22 | text | `ufv_squash_tails` ("`None` leaves a leg as it is": it is `'open'`, and `None` is to mean every slot); `ufv_augmented_frame`, `utv_align_augmented_frame`, `ufv_aligned_augmented_frame` ("a frame's boundary bonds are 1": a limitation of these functions, not a fact of frames); module docstring of `ut3_sampling` (open legs written `(r0,)`, `(rd,)`, not `r` wide); `naming_conventions.md` (`ut3_norm_orthogonalized` "always orthogonalizes": it does not orthogonalize); `glossary.md`, `uniform_masks_vs_ranks.md`, `uniform_ranks_and_varieties.md` (a `shape_mask` as a thing the layer has); `howdoi/errors.md` (the message "different padded mode widths `N`", which nothing raises) | Small wrong statements, several older than the unit | A2, E1 | stale text | read | Small |
| 23 | A1 | What takes or returns a direction shaped like a point's cores | A corewise direction has three forms: `(dB, dG, shape)` in `ut3_corewise_add` and the Hessians of the inner product; `(dB, dG)` in `ut3_pushforward` and its companions, `utv_corewise_lift` (out) and `_transpose` (in), the geometries, `ut3_corewise_from_t3`, `fit_variables`; `(dB, dG)` in the 9 sampling functions that take or return one | Issue 9 keeps the first; its "about five signatures" is short | unfinished | read | One rule, applied in the two remaining parts of step 3 and in step 5. Medium |
| 24 | B1 | 12 functions, by name under issue 11 below | A mode size above the width `N` is accepted | Checked once, where supercores are made | known, list completed | run | As the plan says; the class already refuses it. Small |
| 25 | E2 | `ut3svd`, `_ut3svd_shared_supercores` | The singular values of a **leg** are computed, sorted, and then placed on the leg's real slots, the largest on the first real slot. On a leg slot `k` is component `k`, and these numbers belong to no component | No special case for legs; ordering only on interior edges | other: an oddity in the meaning, no leg is moved | run | Decide in step 4: leave the leg's row sorted from slot 0, or do not report it. Small |
| 26 | A1 | Tier 2, and the functions of coordinates | Tier 2 functions take one bundle `(tucker_supercore, tt_supercore, shape, masks)`; `utv_corewise_inner`, `ufv_coordinates_sum_stack`, `ut3coordinates_to_t3coordinates`, `ufv_apply_coordinates_masks` and the three `ufv_..._share/tied...` functions of `sharing` take `shape` as an argument of its own | Supercores and masks side by side; coordinates beside their frame | unfinished (steps 3 and 4) | read | As planned |

Counts by kind: deviations in behaviour or form 4 (1, 2, 9, 10); backend comparisons to move 4 (3, 4, 7, 8); backend masks its inputs 2 rows, about 45
functions (5, 6); tests of a retired behaviour 1 row, about 20 tests or helpers (13); stale text 8 (11, 12, 14 to 18, 22);
leftovers 3 (19 to 21); unfinished or other 4 (23 to 26).

### Backend functions that mask their inputs

"New" is what steps 1 to 3 wrote. Everything else is older and only had its calls adapted.

| Group | Functions | When |
|---|---|---|
| A. The computation does not need the masks | **New:** `ut3_linalg._masked_to_meet` (callers: finding 4); `fitting.fit_variables` with `_masked_coordinates`, `_masked_cores`, `_masked_data` (the engine used to mask); `UniformManifoldGeometryOps.tangential_curvature` (the kernel used to mask); the masking of the point in `geometry._uniform_manifold_curvature_data`; `experimental` `ut3_weighted_norm` and, through `_masked_to_meet`, `ut3_weighted_inner` | steps 1 to 3 |
| | **Older, linear or bilinear:** `utv_corewise_inner`, `_utv_corewise_norm`, `utv_to_ut3` (the coordinates, to size them; `utv_to_ut3_on_point_legs` through it), `ufv_squash_tails`, `utv_squash_tails`, `ufv_coordinates_sum_stack`, `utv_corewise_lift`, `utv_corewise_lift_transpose`, `ufv_centers_consistency_residual` (with `_masked_frame_as_ragged`), `UniformCorewiseGeometryOps.riesz`, `_uniform_additive_retraction` | wait for step 3's remaining parts and step 5 |
| | **Older, at an orthonormal frame:** `utv_orthogonal_gauge_projection`, `utv_oblique_gauge_projection`, `utv_gauge_residual`, `utv_project_ut3_onto_tangent_space` (frame and T3), `ufv_shared_frame_data`, `ufv_share_tucker_coordinates`, `ufv_share_tucker_coordinates_corewise`, `ufv_tied_coordinates_residual`, `ut3_sharing_residual` (and `ut3_tucker_factors_shared`) | step 4 |
| B. The computation needs the masks, and the input is masked as well | `ut3_orthogonality_residual`, `ufv_frame_orthogonality_residual`; `ut3_down_orthogonalize_tucker_cores`, `ut3_up_orthogonalize_tt_cores`, `ut3_left_orthogonalize_tt_cores`, `ut3_right_orthogonalize_tt_cores`; `ut3svd`, `_reduce_left_to_right` (so `ut3_rank_adjustment_sweep`, `uniform_minimal`); `ut3_orthogonal_representations`; `utv_retract` through `utv_to_ut3` and `ut3svd`; `ufv_lift_factors`, `ufv_tied_lift_factors`; `ufv_augmented_frame`, `ufv_augmented_centers`, `_utv_align_kernel`; `ufv_compact_frame` | step 4; all older |
| Already as the principle says | All functions of `(tucker_supercore, tt_supercore, shape)`; `ut3svd_supercores`, `down_orthogonalize_tucker_supercores`, `up_orthogonalize_tt_supercores` ("assumed masked"); the 19 sampling functions and the engine; `ut3_pushforward` (masks nothing: junk of `x` stays junk, run); `ufv_point_cores` | |

`fit_variables` is where the plan and the principle part: `PLAN.html`, section 5, has "the caller of a fit masks by the rank masks only", and that caller is
itself a backend function. Under the principle the frontend, or the optimizer that holds the masks, masks once before the loop.

### Backend functions that refuse on mask values

`PLAN.html`, issue 1, completed. The first row is finding 3; `ut3_require_same_slots` itself is the tool and stays.

| What is compared | Functions |
|---|---|
| Two legs, slot by slot | `ut3_concatenate_masks`, `ufv_concatenate` (`utv_concatenate`), `utv_project_ut3_onto_tangent_space`, `ufv_augmented_centers`, `ut3_linalg._masked_to_meet` |
| A real slot past a width | `ut3_narrowed`; `ufv_compact_frame` and `uniform_augmented_frames._level_masks` |
| Counts of real slots against other ranks | `ufv_augmented_frame` (the old frame's counts; a gain that exceeds the block; a target below the old frame), `ufv_augmented_centers`, `utv_align_augmented_frame`, `ufv_aligned_augmented_frame`, `ut3_corewise_from_t3`; `linalg.pad_safe_pinned_completion` (seeds against real rows) |
| Equal masks or ranks within a sharing group | `sharing._validate_group_tucker_rank_masks`, called by `ut3svd`, `ut3_rank_adjustment_sweep`, `utv_to_ut3`, `ut3_tie_tucker_factors`, `ut3_sharing_residual`, `ufv_shared_frame_data`, `ufv_share_tucker_coordinates_corewise` and `experimental` `ut3_tucker_weights_sharing_residual`; `ranks.compute_raw_sweep_ranks`; `ufv_augmented_frame`, `utv_align_augmented_frame` |
| A structure a geometry holds | `UniformManifoldGeometryOps.require_frame_structure` (masks equal; a prefix at the far bonds), and the checks `from_point` states (minimal ranks, prefix masks) |
| By signature | Finding 8; and the stated properties `squashed`, `minimal ranks`, `prefix masks`, read from mask values |

Two functions **branch** on mask values without refusing, which a traced mask cannot do: `_real_slots_first` (returns its input where there is no gap) and
`ut3_rank_adjustment_sweep` (orthogonalizes first where a Tucker rank exceeds its mode size).

### Tests that assert what is in junk slots

| Where | What is asserted |
|---|---|
| `tests/_uniform_legs.py::at_slots`, used by a dozen files; `test_uniform_legs.py` (`TestWhereTwoLegsMeet.value`, `test_messages`); `test_dispatch.py::test_jit_the_outgoing_messages` | An open leg, or an outgoing message, is zero off the real slots |
| `test_sampling_uniform.py` (`check_real_and_zero`, `test_a_result_shaped_like_cores_is_masked`, which **requires** the unmasked result to fail) and `test_sampling_functions.py::assert_blocks`; `test_uniform_probing.py::_assert_hygiene`, `_assert_needs_the_masks`; `test_uniform_chain_functions.py::TestTheMethodsMask` ("a covector is zero there"); `test_uniform_base_point_cotangent.py` | A covector is zero in junk slots |
| `backend/test_uniform_augmented_frame.py` (`junk_is_zero`, seven uses) and two uses in `test_dispatch.py`; `backend/test_zero_reference.py`; `backend/test_uniform_curvature.py` (`_compare`, `_compare_levels`); `test_uniform_tangent_vectors.py::test_stack_elements_with_different_masks`; `test_sharing.py::test_companion_matches_ragged_and_dense` | A frame, the lift, a sum over a stack, a group spectrum: exactly zero |
| `test_data_preparation.py` (two tests) | The junk of `ut3_unscale_modes`'s result, which is zero only because the test masked the input |
| `test_uniform_tucker_tensor_train.py` (`test_randn_padding_is_masked`, `test_t3svd_at_any_norm`); the three `test_randn_zero_padding_keyword` | Constructors, spectra, `zero_padding=` |
| `test_uniform_weighted.py` (reciprocal and square root) | A weight's junk is a finite zero (step 7) |

Not of this kind: tests of the masking functions themselves, and tests that a packed probe result is zero past each mode's size (the mode axis is `shape`'s).
No test puts nan or inf into junk slots of a uniform T3 or frame.

## The rules, one by one

| Rule | Verdict |
|---|---|
| A1 | Agrees for the algebra of a T3. Not yet: sampling, frames, tier 2 (26, 23) |
| A2 | Agrees in code: no mask holds a shape. Text: 15, 22 |
| A3 | Agrees: no new class; the frontend classes wait for step 7 |
| A4 | Not built. Every function of masks refuses a traced mask, and a concrete jax one (run) |
| A5 | Partly: a T3, a frame, coordinates and a corewise vector have one. `ufv_apply_frame_masks` takes one bundle and drops the shape |
| B1 | Agrees: a traced shape is refused by name (run). 24 |
| B2 | Agrees for the shapes of operands, eager and under `jit` (tested). The index: 2 |
| B3 | Agrees for the algebra. `ut3_to_dense`, `norm`, `inner`, `inner_product`, the derivatives, `even_out`, the difference norm and `ut3_apply_masks` read through the shape; no function was found that needs it and lacks it. Sampling: the caller does it |
| B4 | Agrees |
| B5 | No masks in the engine and none in its keys (tested: `test_two_rank_patterns_are_one_program`). The shape is not built |
| C1 | Deviates: 10, 12 |
| C2 | Agrees wherever it was probed |
| C3 | Deviates: 10, 11, 13 |
| D1, D2 | Agree. No width is taken from a mask's values. The widths computed from ranks are those of conversions and constructors, whose ranks are given integers or shapes. `ufv_zero_point_frame` works through the ragged layer but returns the template's widths (step 4) |
| D3 | Agrees |
| E1 | Agrees; text: 22 |
| E2 | No function moves a leg's slots. 25 is an oddity beside it |
| E3 | Agrees for the direct sum and widening. No uniform product exists |
| E4 | Agrees; text: 17 |
| E5, E6 | Agree: one block order, the end masks, both companions of each. The companions mask: 9 |
| E7 | Agrees, and tested: capping a leg in the T3-SVD fails 6 tests |
| E8 | Deviates in form: 9 |
| E9 | Agrees |
| F1 | Agrees except 1. Unchecked by design: a `BoundaryMessage`, and the raw `ut3_inner`, `ut3_inner_product`, their derivatives and `_ut3_difference_norm` |
| F2 | Agrees: compared on the common width |
| F3 | Deviates: 3, 4, 7, 8 |
| F4 | Not built: a traced mask is refused, not skipped |
| F5 | A picture |
| G1 | Agrees for everything built. Every function of the supercores has a dense test in `tests/test_uniform_chain_functions.py`, except `ut3_zipper_boundary` |
| G2 | Agrees |
| G3 | As it says; with the principle: 6 |
| G4 | Agrees in the backend; the caller's half sits in the backend (4) |
| H1 to H6 | Not built (step 7) |
| I1, I2 | Not built (step 6) |
| I3 | Agrees: not touched by the unit |
| J1, J3, J4 | Nothing to check |
| J2 | Text: 18 |

**Built, and with no test that would catch a break:**

- `ut3_pushforward_boundaries` and `ut3_corewise_from_t3` are named in no test; the first is tested through the method that calls it.
- `ut3_zipper_boundary` is not in `tests/test_uniform_chain_functions.py`; other files test it.
- The full weight masked by `fit_variables` (20): untested because it changes nothing.
- F1 at `local_model` (1): no test, and it fails.
- For the raw inner product with an `'open'` leg, that legs which do not fit are summed over the slots real in both is shown by a doctest; no test was found that states it (inferred).
- `ut3_pushforward`, its companions, `ut3_narrowed` and most `..._masks` functions have no case in `tests/test_dispatch.py`. They will need one when masks may be traced.

## The open issues of `PLAN.html`

| Issue | Verdict |
|---|---|
| 1 Backend functions that refuse on mask values | Confirmed and **extended**: missing were `_masked_to_meet`, `ufv_concatenate`, `ufv_compact_frame` with `_level_masks`, the counts in the four functions of augmented frames, `ut3_corewise_from_t3`, the sharing checks, `require_frame_structure`, and the two that branch |
| 2 A seam where masks differ | Confirmed. What `ut3_concatenate_masks` would return without the check is the left piece's mask at that bond |
| 3 The edits to the sentences | Overtaken: the statement is being rebuilt |
| 4 Sampling in the older form | Confirmed: the 13 functions of `ut3_sampling`, the 6 of `utv_sampling`, `ut3_unscale_modes`, `ufv_point_cores`, `ufv_apply_frame_masks`, `uniform_index` with its callers, `frame_form`, `frame_shape` |
| 5 Names | Add `ut3_inner_product` as the name `inner` gives itself (21), and `apply_masks` against `masked` |
| 6 One family of functions | Nothing built |
| 7 Weights | Confirmed; six functions depend on the matcher comparing masks (8) |
| 8 Shared factors | **Corrected**: seven library functions check, not four, and one experimental one |
| 9 Directions carry the shape | **Extended**: three forms are in use (23) |
| 10 Orthogonal on the real mode sizes only | See 19 |
| 11 A mode size above the width | **Corrected**, by name (run). Accepted: `ut3_reverse`, `ut3_segment`, `ut3_concatenate`, `ut3_widened`, `ut3_squash_tails`, `ut3_corewise_add`, `ut3_stack`, `ut3_unstack`, `ut3_direct_sum`, `ut3_direct_sum_stack`, `ut3_scale`, `ut3_norm_orthogonalized`. Refused: whatever reads through the shape, `ut3_to_dense`, every function that takes the masks, and the class |
| 12 The ragged block order | Confirmed (`tv_to_t3`) |
| 13 An index out of range | Confirmed (2) |
| 14 In which modes the frontend compares | Confirmed: `inner` with open legs compares under `jit` too, since the masks are still constants |
| 15 The matcher reads mask values | Confirmed: the six functions, all experimental |
| 16, 17 | Not examined beyond reading |
| 18 Core-shaped directions at a frame | Confirmed: bare pairs today |
| 19 Issue 10 is less than it says | **Settled for the norm** (run): `_ut3_left_orthogonalized` is orthonormal on the whole width `N`, not on the real mode sizes, where the Tucker **width** `n` exceeds a mode size `N[i]`: a completion row then lies wholly past it. For `n <= N[i]` no deviation was seen, also at a chain masked to one row. The value of the norm is right either way |

## Questions this raises

| | Question | What I would do |
|---|---|---|
| 1 | If a backend function assumes masked input (the principle) and none promises masked output (C3), then a chain of backend calls has to mask between steps, wherever a step may write junk: an SVD, a transpose, a retraction. Who does it, and does a docstring say so? | Say for each function whether masked input gives masked output, as a plain fact, and keep C3 for everything else. It is what a raw user has to know |
| 2 | Is `fit_variables` a backend function in the sense of the principle, or the caller with masks? | The caller, until step 5; then the masks are applied once, before the loop |

## Expected to be unfinished, listed once

The frontend classes hold shape and masks and do the comparing and masking (step 7). Tier 2 takes host masks, with "always host numpy" and "static structure" in the module
docstrings of `ut3_masking`, `ufv_masking`, `ut3_constructors`, `ut3_svd`, `ut3_orthogonalization` and in about 14 pages of `docs/` (step 4 and 8). The optimization layer has masks in
its keys (step 5). The remaining parts of step 3.

## What was swept, and what was not reached

**Swept**, by search over `t3toolbox`, `docs`, `tests`, `examples`, `CHANGELOG.md` and the project guide: words for junk, padding, zero, finite, nan; `+` and gaps; masks on entry; real lengths; shape in
masks; removed names; every signature of the backend for its form; every `raise` that speaks of masks, ranks or slots; every call of a masking function, compared with the state before the
unit; every mask letter used in two arguments; widths from ranks; the three JSON lists, whose uniform entries describe the present state; rule, piece and step numbers of this unit, of which none are
in the library or docs.

**Read closely:** `ut3_masking`, `ut3_operations`, `ut3_linalg`, `ut3_conversions`, `ut3_constructors`, `ut3_orthogonalization`, `ut3_svd`, `ufv_masking`, `ufv_operations`, `ufv_conversions`, `utv_operations`,
`uniform_augmented_frames`; `ut3_sampling`; the change since step 1 to the engine, the optimization layer, the two uniform frontend modules, `manifold`, `fitting`; the uniform pages of `docs/`;
`test_uniform_chain_functions.py`.

**Run:** short snippets (shapes, indices, traced shapes and masks, legs, orthogonality), and eleven one-line changes in a scratch copy with the test files that should notice them.

**Not reached:** the bodies of the functions of `experimental/` beyond their masking and signatures; the how-do-I pages line by line (their code is tested; their prose was searched, not read);
`optimizers.py`; `utv_sampling`'s docstrings; the `.tex` notes; anything on a GPU or on the older of the two environments; the whole suite.
