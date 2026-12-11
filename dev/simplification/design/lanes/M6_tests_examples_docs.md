# Lane M6: what the redesign reaches in the tests, the examples and the docs

Scope: `tests/` (87 Python files, 61,000 lines, 2,085 test functions), `examples/` (14 programs, plus 145 how-do-I
programs in `examples/howdoi/`), `docs/` (with 21 how-do-I pages in `docs/howdoi/` and 25 contributor pages), and
`dev/dry_port_t3polynomial/`. Nothing was run except the census scripts. Scripts and raw output, all in this folder:
`m6_census.py` → `m6_census.csv` (per file, per pattern); `m6_eq_candidates.py` → `m6_eq_candidates.txt` (585
candidate comparison lines in the tests, the input to section 3); `m6_centers_as_tangent.txt` (section 3.4).

## 1. Census of use

Regexes on every `.py`, `.md`, `.rst`, `.txt` file. **Read the noisy columns with care**: `.norm(` and `.inner(` also
catch `x.norm()` / `x.inner(y)` on a T3 (unchanged); `corewise_equal` also catches it on T3s, `PackedVectors` and the
`corewise` module helper (unchanged; only the frame/tangent/variations ones leave); `squash_tails` is mostly the T3
operation and `to_dense(squash_tails=)` (unchanged; only 2 test files pass it to an orthogonal representation:
§4); `.retract(` also catches `LocalModel.retract`; `frame store index` is a loose regex (`left[`, `R[`, `.data[2]`)
and section 4.4 gives a tighter count; `T3 corewise methods` (`probe_corewise_tangent` etc.) only change the type of
argument and result; `weighted_norm` includes `t3_weighted_norm` on T3s with `T3Weights`.

### 1.1 By pattern and area

| pattern | tests | examples | examples/howdoi | docs | docs/howdoi | docs/contributor | dry_port | all | files hit |
|---|---|---|---|---|---|---|---|---|---|
| `T3Variations` | 56 | 0 | 5 | 22 | 47 | 0 | 0 | 130 | 33 |
| `UT3Variations` | 81 | 0 | 4 | 7 | 33 | 1 | 0 | 126 | 27 |
| `UT3VariationsMasks` | 16 | 0 | 0 | 2 | 0 | 1 | 0 | 19 | 6 |
| `T3FrameWeights` | 23 | 0 | 9 | 21 | 44 | 4 | 0 | 101 | 21 |
| `UT3FrameWeights` | 19 | 0 | 2 | 9 | 30 | 1 | 0 | 61 | 14 |
| `absorb_weights` | 43 | 0 | 29 | 27 | 76 | 9 | 0 | 184 | 16 |
| `weighted_inner` | 33 | 0 | 8 | 8 | 46 | 3 | 0 | 98 | 14 |
| `weighted_norm` | 63 | 0 | 35 | 9 | 82 | 3 | 0 | 192 | 16 |
| `SharedGeometry` | 16 | 0 | 0 | 3 | 25 | 2 | 0 | 46 | 10 |
| `shared_manifold` | 36 | 4 | 1 | 7 | 8 | 1 | 0 | 57 | 15 |
| `shared_corewise` | 15 | 0 | 1 | 4 | 8 | 1 | 0 | 29 | 10 |
| `UNIFORM_MANIFOLD` | 178 | 9 | 79 | 15 | 133 | 0 | 1 | 415 | 78 |
| `UNIFORM_COREWISE` | 58 | 0 | 9 | 6 | 23 | 0 | 0 | 96 | 36 |
| `.project(` | 74 | 2 | 10 | 2 | 14 | 1 | 0 | 103 | 26 |
| `.project_oblique(` | 6 | 0 | 12 | 0 | 15 | 0 | 0 | 33 | 21 |
| `.frame(` | 181 | 0 | 105 | 3 | 116 | 3 | 0 | 408 | 116 |
| `.retract(` | 76 | 4 | 20 | 6 | 25 | 0 | 0 | 131 | 40 |
| `.inner( (not np)` | 73 | 0 | 30 | 3 | 40 | 0 | 0 | 146 | 47 |
| `.norm( (not linalg)` | 43 | 0 | 49 | 9 | 62 | 4 | 0 | 167 | 53 |
| `corewise_inner` | 70 | 10 | 12 | 8 | 46 | 3 | 0 | 149 | 37 |
| `corewise_norm` | 128 | 2 | 6 | 10 | 28 | 3 | 0 | 177 | 36 |
| `corewise_equal` | 47 | 0 | 45 | 4 | 109 | 1 | 0 | 206 | 45 |
| `include_shift` | 13 | 0 | 7 | 3 | 10 | 1 | 0 | 34 | 18 |
| `squash_tails` | 55 | 0 | 25 | 7 | 140 | 3 | 0 | 230 | 43 |
| `orthogonal_representations` | 259 | 5 | 20 | 28 | 97 | 15 | 0 | 424 | 75 |
| `Frame.from_t3` | 21 | 0 | 2 | 1 | 13 | 0 | 0 | 37 | 13 |
| `frame.to_t3()` | 3 | 0 | 8 | 0 | 10 | 0 | 0 | 21 | 11 |
| `consistency_residual` | 152 | 0 | 0 | 0 | 0 | 1 | 0 | 153 | 8 |
| `is_consistent` | 37 | 0 | 0 | 1 | 0 | 0 | 0 | 38 | 7 |
| `probe/apply/entries_transpose` | 132 | 3 | 0 | 21 | 0 | 0 | 0 | 156 | 18 |
| `Vc=` | 29 | 0 | 0 | 0 | 0 | 0 | 0 | 29 | 14 |
| `left/right_ranks` | 57 | 0 | 4 | 10 | 15 | 0 | 0 | 86 | 20 |
| `left/right_tt_cores` | 41 | 0 | 4 | 7 | 8 | 0 | 0 | 60 | 13 |
| `frame store index` | 322 | 0 | 11 | 39 | 13 | 11 | 0 | 396 | 54 |
| `corewise_frame` | 20 | 0 | 2 | 1 | 14 | 2 | 0 | 39 | 12 |
| `T3 corewise methods` | 413 | 0 | 0 | 22 | 0 | 3 | 0 | 438 | 25 |
| `variation (identifier)` | 1551 | 8 | 180 | 275 | 919 | 51 | 0 | 2984 | 158 |

Totals: 332 files scanned, 255 with at least one hit; 5,215 hits excluding `variation`, 2,984 `variation` hits
(1,551 tests, 1,099 docs incl. how-do-I, 188 examples incl. how-do-I).

**Lines in the tests carrying a redesigned name, by kind of change** (one line can count in two rows; 2,270
distinct lines; `scale=` in the gauge-scale row is slightly noisy):

| Change | Lines | Files |
|---|---|---|
| `T3Variations` / `UT3Variations` / `.variations` / `tucker_variations` / `tt_variations` / `variation_shapes` | 524 | 39 |
| `UNIFORM_MANIFOLD`, `UNIFORM_COREWISE`, `SharedGeometry`, `shared_manifold`, `shared_corewise` | 268 | 26 |
| the orthogonal representations (now return a base point) | 265 | 28 |
| `T3Frame.from_t3`, `consistency_residual`, `is_consistent` | 223 | 23 |
| corewise methods of the tensor classes, `t3_corewise_frame` | 226 | 17 |
| geometry `.frame(` → `.base_point(` | 176 | 29 |
| `corewise_inner` / `corewise_norm` → `coordinate_dot` / `coordinate_norm` | 168 | 22 |
| edge weights (experimental) | 161 | 5 |
| the recorded gauge scale (`_gauge_scale`, `scale=`) | 108 | 20 |
| `.project(` / `.project_oblique(` | 79 | 15 |
| `left_ranks`, `right_ranks`, `left_tt_cores`, `right_tt_cores` | 66 | 11 |
| transposes on the tangent (move to the frame, return a cotangent) | 57 | 10 |
| `Vc=` → `centers=` | 29 | 14 |
| `include_shift` | 13 | 4 |

### 1.2 By file (files with at least 10 hits excluding `variation`; the rest are in `m6_census.csv`)

| file | lines | hits (excl. `variation`) | `variation` | largest patterns |
|---|---|---|---|---|
| `docs/howdoi/weights.md` | 810 | 278 | 78 | `absorb_weights` 76, `weighted_norm` 70, `weighted_inner` 44, `T3FrameWeights` 32 |
| `tests/test_dispatch.py` | 4523 | 245 | 114 | `T3 corewise methods` 50, `UNIFORM_MANIFOLD` 22, `orthogonal_representations` 22, `frame store index` 18 |
| `tests/test_frame_variations_format.py` | 659 | 181 | 122 | `left/right_ranks` 32, `frame store index` 30, `T3Variations` 26, `left/right_tt_cores` 22 |
| `tests/test_uniform_manifold.py` | 1579 | 169 | 120 | `corewise_norm` 26, `.frame(` 20, `UNIFORM_MANIFOLD` 17, `UNIFORM_COREWISE` 15 |
| `tests/backend/test_frame_consistency.py` | 809 | 152 | 1 | `consistency_residual` 96, `frame store index` 29, `squash_tails` 21, `orthogonal_representations` 6 |
| `tests/test_manifold.py` | 1282 | 149 | 100 | `orthogonal_representations` 48, `corewise_norm` 18, `corewise_inner` 13, `probe/apply/entries_transpose` 12 |
| `tests/test_ragged_sequences.py` | 1626 | 145 | 43 | `T3 corewise methods` 96, `probe/apply/entries_transpose` 28, `frame store index` 6, `.frame(` 5 |
| `tests/test_packed_frontend.py` | 1115 | 141 | 0 | `T3 corewise methods` 76, `probe/apply/entries_transpose` 25, `UNIFORM_MANIFOLD` 21, `UNIFORM_COREWISE` 8 |
| `tests/test_fitting.py` | 1527 | 139 | 75 | `UNIFORM_MANIFOLD` 31, `corewise_inner` 20, `.retract(` 15, `UNIFORM_COREWISE` 9 |
| `tests/test_uniform_frame_variations_format.py` | 1240 | 133 | 203 | `UT3Variations` 39, `orthogonal_representations` 28, `is_consistent` 15, `consistency_residual` 14 |
| `docs/howdoi/tangent_vectors.md` | 1008 | 128 | 101 | `orthogonal_representations` 21, `.frame(` 19, `UNIFORM_MANIFOLD` 13, `.retract(` 11 |
| `tests/test_sharing.py` | 1951 | 115 | 106 | `shared_manifold` 22, `.frame(` 19, `orthogonal_representations` 17, `UNIFORM_MANIFOLD` 9 |
| `tests/backend/test_curvature.py` | 2619 | 113 | 47 | `T3 corewise methods` 31, `frame store index` 29, `.project(` 13, `orthogonal_representations` 12 |
| `docs/howdoi/checking.md` | 907 | 112 | 42 | `corewise_equal` 42, `.norm( (not linalg)` 21, `squash_tails` 13, `UNIFORM_MANIFOLD` 11 |
| `tests/test_uniform_weighted.py` | 863 | 105 | 19 | `weighted_norm` 34, `absorb_weights` 17, `weighted_inner` 15, `UT3FrameWeights` 14 |
| `tests/test_weighted.py` | 499 | 95 | 30 | `weighted_norm` 24, `absorb_weights` 18, `weighted_inner` 14, `T3FrameWeights` 13 |
| `docs/howdoi/shared_factors.md` | 940 | 93 | 50 | `SharedGeometry` 25, `orthogonal_representations` 12, `shared_manifold` 8, `shared_corewise` 8 |
| `docs/howdoi/orthogonalize.md` | 803 | 78 | 75 | `orthogonal_representations` 34, `left/right_tt_cores` 8, `squash_tails` 7, `Frame.from_t3` 6 |
| `docs/howdoi/arithmetic.md` | 960 | 77 | 34 | `UNIFORM_MANIFOLD` 14, `.norm( (not linalg)` 13, `.inner( (not np)` 12, `corewise_inner` 9 |
| `tests/test_uniform_probing.py` | 980 | 72 | 31 | `probe/apply/entries_transpose` 27, `T3 corewise methods` 20, `.frame(` 7, `UT3Variations` 3 |
| `docs/howdoi/reproducible.md` | 472 | 69 | 58 | `corewise_equal` 25, `orthogonal_representations` 12, `T3Variations` 8, `.frame(` 6 |
| `tests/backend/test_uniform_curvature.py` | 1885 | 61 | 55 | `.project(` 13, `T3 corewise methods` 12, `frame store index` 10, `orthogonal_representations` 9 |
| `docs/howdoi/create.md` | 956 | 60 | 88 | `corewise_equal` 17, `T3Variations` 11, `UT3Variations` 9, `UNIFORM_MANIFOLD` 9 |
| `tests/backend/test_optimizers.py` | 2737 | 59 | 2 | `corewise_norm` 15, `.inner( (not np)` 11, `.project(` 8, `.frame(` 8 |
| `docs/howdoi/modes.md` | 651 | 59 | 36 | `squash_tails` 28, `UNIFORM_MANIFOLD` 6, `T3FrameWeights` 4, `corewise_equal` 4 |
| `tests/test_equality_semantics.py` | 327 | 56 | 19 | `corewise_equal` 24, `orthogonal_representations` 12, `corewise_inner` 6, `UT3Variations` 3 |
| `docs/howdoi/ragged_uniform.md` | 628 | 56 | 94 | `weighted_norm` 12, `UT3Variations` 11, `UT3FrameWeights` 11, `T3FrameWeights` 8 |
| `tests/test_optimizers_frontend.py` | 1490 | 53 | 2 | `UNIFORM_MANIFOLD` 28, `shared_manifold` 6, `.frame(` 5, `UNIFORM_COREWISE` 4 |
| `tests/test_frontend_sampling.py` | 403 | 50 | 5 | `T3 corewise methods` 41, `probe/apply/entries_transpose` 5, `.frame(` 2, `UNIFORM_MANIFOLD` 1 |
| `docs/weighting.md` | 224 | 50 | 17 | `T3FrameWeights` 10, `absorb_weights` 9, `weighted_norm` 7, `weighted_inner` 6 |
| `tests/oracle_sweeps/o1_uniform.py` | 258 | 49 | 12 | `UNIFORM_MANIFOLD` 18, `.retract(` 7, `orthogonal_representations` 6, `T3 corewise methods` 6 |
| `docs/howdoi/errors.md` | 967 | 48 | 58 | `.frame(` 16, `UNIFORM_MANIFOLD` 14, `T3Variations` 9, `squash_tails` 4 |
| `tests/backend/test_geometry.py` | 597 | 46 | 18 | `.frame(` 13, `orthogonal_representations` 8, `.inner( (not np)` 7, `consistency_residual` 4 |
| `tests/test_sampling_definitions.py` | 2245 | 45 | 35 | `frame store index` 45 |
| `tests/test_sampling_functions.py` | 738 | 45 | 20 | `T3 corewise methods` 26, `.frame(` 8, `corewise_frame` 5, `frame store index` 3 |
| `docs/howdoi/outside_tools.md` | 789 | 45 | 119 | `T3Variations` 9, `corewise_inner` 9, `UNIFORM_MANIFOLD` 7, `.frame(` 7 |
| `tests/test_tucker_tensor_train.py` | 3246 | 43 | 0 | `corewise_norm` 20, `T3 corewise methods` 15, `squash_tails` 3, `probe/apply/entries_transpose` 2 |
| `docs/howdoi/safety.md` | 688 | 42 | 23 | `UNIFORM_MANIFOLD` 13, `.frame(` 11, `.inner( (not np)` 6, `UNIFORM_COREWISE` 5 |
| `docs/howdoi/stacking.md` | 900 | 42 | 24 | `UNIFORM_MANIFOLD` 8, `.frame(` 7, `.norm( (not linalg)` 7, `corewise_inner` 6 |
| `docs/glossary.md` | 801 | 40 | 64 | `absorb_weights` 5, `frame store index` 4, `T3FrameWeights` 3, `orthogonal_representations` 3 |
| `docs/howdoi/tensor_trains.md` | 701 | 35 | 0 | `squash_tails` 32, `frame store index` 3 |
| `docs/naming_conventions.md` | 258 | 33 | 18 | `absorb_weights` 9, `T3 corewise methods` 7, `orthogonal_representations` 6, `squash_tails` 4 |
| `docs/sampling_variables.md` | 431 | 33 | 3 | `frame store index` 32, `orthogonal_representations` 1 |
| `docs/howdoi/marginals.md` | 539 | 32 | 6 | `squash_tails` 14, `.inner( (not np)` 8, `UNIFORM_MANIFOLD` 6, `.frame(` 4 |
| `tests/backend/test_uniform_fitting.py` | 449 | 31 | 8 | `UNIFORM_MANIFOLD` 5, `.inner( (not np)` 5, `.frame(` 4, `frame store index` 4 |
| `tests/test_uniform_tucker_tensor_train.py` | 960 | 27 | 1 | `squash_tails` 19, `.inner( (not np)` 4, `.norm( (not linalg)` 2, `frame store index` 2 |
| `tests/oracle_sweeps/o1_ragged.py` | 323 | 27 | 17 | `.retract(` 5, `T3 corewise methods` 4, `.norm( (not linalg)` 3, `probe/apply/entries_transpose` 3 |
| `tests/backend/test_padded_frame.py` | 1124 | 27 | 40 | `frame store index` 25, `orthogonal_representations` 2 |
| `docs/howdoi/ranks.md` | 782 | 27 | 19 | `orthogonal_representations` 10, `UNIFORM_MANIFOLD` 7, `.frame(` 4, `frame.to_t3()` 3 |
| `tests/backend/test_uniform_padded_frame.py` | 881 | 26 | 33 | `orthogonal_representations` 13, `frame store index` 13 |
| `tests/backend/test_padded_start.py` | 1039 | 24 | 8 | `.frame(` 9, `orthogonal_representations` 6, `consistency_residual` 3, `.inner( (not np)` 2 |
| `tests/test_sampling_typed.py` | 778 | 23 | 32 | `T3 corewise methods` 9, `.frame(` 5, `frame store index` 5, `T3Variations` 2 |
| `docs/batching_and_stacking.md` | 490 | 23 | 51 | `T3Variations` 11, `probe/apply/entries_transpose` 5, `left/right_tt_cores` 2, `T3 corewise methods` 2 |
| `docs/numerical_contracts.md` | 263 | 23 | 7 | `.norm( (not linalg)` 5, `.retract(` 3, `orthogonal_representations` 3, `.frame(` 2 |
| `docs/contributor/weighted_internals.md` | 195 | 23 | 19 | `absorb_weights` 9, `T3FrameWeights` 4, `weighted_inner` 3, `weighted_norm` 3 |
| `docs/howdoi/rounding.md` | 576 | 23 | 0 | `squash_tails` 17, `.retract(` 2, `UNIFORM_MANIFOLD` 1, `.frame(` 1 |
| `docs/howdoi/numpy_jax.md` | 686 | 22 | 10 | `.norm( (not linalg)` 8, `UNIFORM_MANIFOLD` 5, `.frame(` 4, `T3Variations` 2 |
| `examples/howdoi/weights_uniform.py` | 57 | 20 | 0 | `weighted_norm` 9, `absorb_weights` 3, `weighted_inner` 2, `UNIFORM_MANIFOLD` 2 |
| `tests/backend/test_zero_reference.py` | 444 | 19 | 6 | `.inner( (not np)` 4, `.project(` 3, `.frame(` 3, `UNIFORM_MANIFOLD` 2 |
| `docs/api_reference.rst` | 149 | 18 | 19 | `absorb_weights` 4, `orthogonal_representations` 3, `T3Variations` 1, `UT3Variations` 1 |
| `tests/test_aligned_padded_frame_frontend.py` | 306 | 17 | 4 | `orthogonal_representations` 11, `UNIFORM_MANIFOLD` 4, `left/right_tt_cores` 2 |
| `tests/test_transposes_typed.py` | 306 | 17 | 8 | `T3 corewise methods` 14, `.frame(` 2, `probe/apply/entries_transpose` 1 |
| `examples/howdoi/shared_factors_tangent.py` | 84 | 17 | 3 | `.project(` 5, `.retract(` 5, `.frame(` 4, `shared_manifold` 1 |
| `tests/backend/test_ranks.py` | 498 | 16 | 2 | `frame store index` 6, `left/right_ranks` 4, `left/right_tt_cores` 4, `Frame.from_t3` 2 |
| `examples/howdoi/weights_tangent.py` | 41 | 16 | 3 | `absorb_weights` 3, `weighted_norm` 3, `T3FrameWeights` 2, `left/right_ranks` 2 |
| `tests/backend/test_tv_operations.py` | 224 | 15 | 26 | `frame store index` 5, `corewise_norm` 4, `.frame(` 3, `left/right_tt_cores` 3 |
| `examples/howdoi/errors_tangent.py` | 83 | 15 | 3 | `.frame(` 10, `UNIFORM_MANIFOLD` 5 |
| `examples/howdoi/weights_stacked.py` | 48 | 15 | 2 | `weighted_norm` 11, `T3FrameWeights` 2, `absorb_weights` 1, `.frame(` 1 |
| `docs/entries_apply_probe.md` | 427 | 15 | 7 | `probe/apply/entries_transpose` 6, `T3 corewise methods` 4, `.project(` 2, `UNIFORM_MANIFOLD` 1 |
| `tests/test_corewise.py` | 156 | 14 | 0 | `corewise_equal` 10, `corewise_norm` 4 |
| `tests/test_engine_data_space.py` | 787 | 14 | 10 | `.frame(` 8, `UNIFORM_MANIFOLD` 2, `frame store index` 2, `T3 corewise methods` 2 |
| `examples/howdoi/arithmetic_uniform_tangent.py` | 32 | 14 | 0 | `UNIFORM_MANIFOLD` 7, `.inner( (not np)` 2, `UNIFORM_COREWISE` 1, `.project_oblique(` 1 |
| `examples/howdoi/orthogonalize_frames.py` | 41 | 14 | 4 | `left/right_tt_cores` 4, `frame store index` 4, `.frame(` 2, `UNIFORM_COREWISE` 1 |
| `examples/howdoi/tangent_vectors_uniform.py` | 46 | 14 | 0 | `UNIFORM_MANIFOLD` 8, `.frame(` 3, `UNIFORM_COREWISE` 1, `.project_oblique(` 1 |
| `examples/howdoi/weights_backend.py` | 45 | 14 | 3 | `absorb_weights` 8, `weighted_inner` 2, `weighted_norm` 2, `corewise_norm` 1 |
| `examples/howdoi/weights_backend_uniform.py` | 55 | 14 | 0 | `absorb_weights` 7, `weighted_inner` 2, `weighted_norm` 2, `corewise_inner` 2 |
| `docs/frame_variations.md` | 170 | 14 | 30 | `left/right_ranks` 6, `corewise_norm` 3, `T3FrameWeights` 2, `T3Variations` 1 |
| `docs/release_notes.md` | 308 | 14 | 16 | `UT3FrameWeights` 3, `UNIFORM_MANIFOLD` 3, `UT3Variations` 2, `T3FrameWeights` 2 |
| `docs/transposes.md` | 224 | 14 | 0 | `probe/apply/entries_transpose` 7, `T3 corewise methods` 7 |
| `tests/test_jax_absent.py` | 370 | 13 | 10 | `consistency_residual` 6, `orthogonal_representations` 3, `is_consistent` 2, `corewise_inner` 1 |
| `examples/howdoi/safety_uniform.py` | 32 | 13 | 0 | `UNIFORM_MANIFOLD` 7, `.inner( (not np)` 3, `.frame(` 2, `UNIFORM_COREWISE` 1 |
| `docs/contributor/curvature_internals.md` | 333 | 13 | 4 | `.norm( (not linalg)` 3, `orthogonal_representations` 3, `T3 corewise methods` 3, `frame store index` 2 |
| `examples/howdoi/modes_tangent.py` | 40 | 12 | 0 | `UNIFORM_MANIFOLD` 3, `.frame(` 3, `.norm( (not linalg)` 3, `.project_oblique(` 2 |
| `examples/howdoi/weights_t3.py` | 69 | 12 | 0 | `absorb_weights` 7, `weighted_norm` 4, `weighted_inner` 1 |
| `tests/test_sampling_graph.py` | 610 | 11 | 13 | `frame store index` 8, `Vc=` 3 |
| `tests/oracle_sweeps/sweep_models.py` | 263 | 11 | 1 | `corewise_inner` 5, `.project(` 2, `UNIFORM_MANIFOLD` 1, `UNIFORM_COREWISE` 1 |
| `examples/howdoi/arithmetic_tangent.py` | 61 | 11 | 0 | `.inner( (not np)` 4, `.frame(` 2, `.norm( (not linalg)` 2, `.project_oblique(` 1 |
| `docs/user_guide.rst` | 542 | 11 | 17 | `T3Variations` 4, `probe/apply/entries_transpose` 3, `left/right_tt_cores` 2, `UT3Variations` 1 |
| `tests/test_least_squares_oracle.py` | 607 | 10 | 18 | `.frame(` 5, `UNIFORM_MANIFOLD` 3, `UNIFORM_COREWISE` 1, `Vc=` 1 |
| `examples/howdoi/arithmetic_backend_uniform_tangent.py` | 36 | 10 | 6 | `corewise_inner` 4, `UNIFORM_MANIFOLD` 3, `UNIFORM_COREWISE` 1, `.frame(` 1 |

## 2. The twenty test files with the most hits: about the redesign, or using it

"Asserts" = the redesign changes what the file asserts (a decision about what the test means). "Inputs" = only how it
builds its inputs and names its calls (a mechanical rewrite).

| File (tests) | Fns | What it tests | Changes |
|---|---|---|---|
| `test_dispatch.py` | 115 | that each operation runs under jax and `jit` with jax leaves (structure, not numbers) | **inputs** (every renamed or moved member is called somewhere; one numeric smoke test is a (c), §3.3) |
| `test_frame_variations_format.py` | 33 | `T3Frame`, `T3Variations`: construction, validation, stack, reverse, `fv_to_t3`, orthonormality, `allclose`, the `squash_tails` flag, hand-made frames with `d+1`-long rank stores | **asserts**: the frame's own definition (d−1 cores, ranks, carriers excluded from orthonormality at `:546-549`), frame `allclose` (`:503-506`), the squash flag (`:551-567`), `variations.allclose` (`:509-511`) |
| `test_uniform_manifold.py` | 104 | `UT3Tangent`: arithmetic, K/C, copy/reverse/pytree, `corewise_*`, gauge, gauge-scale bookkeeping, geometries against ragged | **both**: most use the centers as a stand-in tangent (§3.4; inputs); gauge-scale tests leave; `include_shift` and the `d = 1` raise (§4) are asserts |
| `backend/test_frame_consistency.py` | 39 | `fv_/ufv_frame_consistency_residual` and `fv_/ufv_centers_consistency_residual`, with tails, `d = 1`, overflow | **asserts**: the frame residual is "(D, L) and (D, R) are one tensor", which needs the carriers; its tails fixtures make frames with boundary bonds above 1, which the design forbids |
| `test_manifold.py` | 57 | `T3Tangent` and `MANIFOLD`/`COREWISE` against dense ground truth; gauge projections; gauge scale | **mostly inputs** (dense comparisons survive); `include_shift` (`:711`, `:786-794`), `project` on a random vector (`:413-418`, `:851-900`), gauge-scale tests (`:1136-1280`) are asserts |
| `test_ragged_sequences.py` | 47 | which forms of index and sample the ragged layer accepts | **inputs** (corewise methods typed; the tangent fixture is built from the centers, `:102`) |
| `test_packed_frontend.py` | 40 | `PackedVectors` and the uniform methods taking one | **inputs** (`UNIFORM_*`, corewise methods typed) |
| `test_fitting.py` | 54 | `fitting.LocalModel` against dense truth, every geometry; frontend = backend bitwise | **inputs**, except where it depends on what `LocalModel.gradient` becomes (tangent or cotangent: not decided, §5 gap) |
| `test_uniform_frame_variations_format.py` | 83 | `UT3Frame`, `UT3Variations`, `UT3VariationsMasks`: layout, conversion, masks, garbage robustness | **asserts**: `UT3Variations`/`UT3VariationsMasks` leave; the frame layout (`d−1` slices, `:1059` builds `d+1` left ranks) changes; frame `allclose` (`:1027-1031`) |
| `test_sharing.py` | 78 | the tied projection, retraction, companion, `SharedGeometry` | **inputs** (`shared_manifold` → `shared(MANIFOLD, s)`; tying statements are on coordinates and stay as data comparisons) |
| `backend/test_curvature.py` | 76 | the exact Hessian's blocks against dense truth and finite differences | **inputs** with **indexing hazards** (`R[i + 1]` for `i < d−1`, `:174-196`); the corewise cases with tails stay |
| `test_uniform_weighted.py` | 37 | the uniform edge weights | moves with the experimental folder |
| `test_weighted.py` | 25 | ragged edge weights (frame weights and T3 weights) | moves with the experimental folder |
| `test_uniform_probing.py` | 35 | `UT3Tangent.probe/apply/entries` and their transposes against ragged | **asserts** for the transposes (`T3Tangent.*_transpose` → `T3Frame.*_transpose` returning a cotangent); the rest inputs |
| `backend/test_uniform_curvature.py` | 42 | the uniform exact Hessian against ragged | **inputs**; the `d = 1` "no curvature" tests stay |
| `backend/test_optimizers.py` | 77 | backend optimizers against dense truth | **inputs** (`Vc=`, `include_shift=False` in a dense helper `:255`, `:605`) |
| `test_equality_semantics.py` | 15 | what `allclose` and `corewise_equal` mean on every class | **asserts**: this file is the equality design. Frame `allclose` changes meaning (§3.2), `corewise_equal` leaves these classes, `T3Variations` goes |
| `test_optimizers_frontend.py` | 58 | the frontend optimizers end to end | **inputs** (`UNIFORM_MANIFOLD` 28×, `shared_manifold`) |
| `test_frontend_sampling.py` | 12 | each frontend sampling method is its backend function | **inputs**, with the transposes moved to the frame (`:119-123`) |
| `oracle_sweeps/o1_uniform.py` (+ `o1_ragged.py`) | — | sweeps of every operation against dense truth | **asserts** at one check each: "each of the 2d single-core terms represents X" (`o1_ragged.py:76-77`, `o1_uniform.py:63-64`) builds a tangent from the centers; `gauge_project_idempotent` applies `project` to a vector (`o1_ragged.py:236`, `o1_uniform.py:148`) |

Also with many hits: `test_sampling_definitions.py` (45; the dense reference reads `L[i]`, `R[i]` per site:
indexing hazards, §4.4), `backend/test_geometry.py` (46; the backend geometry's members), `test_sampling_functions.py`
(45; typed corewise methods).

## 3. The equality audit

**What was searched.** Every comparison in the tests that could be between two tangents, two variations objects, or
their arrays: `.allclose(` on these objects; `corewise_equal`; `np.allclose` / `array_equal` / `assert_allclose`; the
library's `cw.corewise_relerr` and `corewise_norm(corewise_sub(a, b))`; and the tests' own comparison helpers
(`_tree_relerr`, `_relerr_trees`, `_relerr_tree`, `_bitwise`, `_sc_close`, `_cerr`, `relerr`, `close`,
`equal_trees`, `assert_same_values`, `_equal_supercores`, …). A script listed 585 candidate lines (`m6_eq_candidates.txt`);
I read each line and, where the line did not settle it, its test.

### 3.1 Counts

| Class | Sites (lines) | Meaning |
|---|---|---|
| already gauge-independent | about 135 | compares `.to_dense()`, a probe/apply/entries output, a norm or an inner product computed by `MANIFOLD`. Nothing to do. |
| **(a)** "the same vector", by `allclose` or by data | about 75 | `(2v − v).allclose(v)`, `w.gradient.allclose(u.gradient)`, `fd` vs `hessian(p)`. Under the new `allclose` they still pass. Where raw arrays are compared, both sides are outputs of the orthogonal projection (gradients, Hessian actions, `project_ambient`, `transport`): the projected representative is unique, so a data comparison is right as it stands (about 45 of the 75, mostly `backend/test_curvature.py`, `test_fitting.py:1164-1248`, `test_sharing.py:878`, `backend/test_optimizers.py:266`, `:741`). |
| **(b)** "the same stored arrays" | about 150 | round trips (save/load, to/from vector, stack/unstack, reverse twice, ragged↔uniform conversion, pytree, to_jax), copies, junk-in-padding against clean, frontend = backend bitwise, identity of two code paths on identical inputs, idempotence of a coordinate map (`test_tv_operations.py:118-120`, `test_zero_reference.py:108`), the tying post-pass (a statement about coordinates). These should compare data; under the design they become `np.array_equal`/`np.allclose` on `.data` (or the new `allclose`, which also passes). |
| **(c)** raw coordinates compared across two paths where only the vector (or nothing) is determined | **3** | listed below |
| **(d)** cannot tell | **0** | |
| frames compared by `allclose` (not tangents, but the ruling's companion) | 13 | **meaning changes**: §3.2 |
| `corewise_equal` on frames, tangents, variations | 14 | the method leaves these classes (SPEC §9); the tests of the method itself go, the others become `np.array_equal` on `.data` |

The suite largely follows `docs/contributor/testing_strategy.md`: where two paths could differ in gauge it compares
dense tensors. What it does widely instead is **use the centers as if they were a tangent** (§3.4), which the design
makes impossible.

### 3.2 Frame `allclose` changes meaning: 13 sites that assume today's

Today `T3Frame.allclose` compares the **base point**, gauge-invariantly (`test_equality_semantics.py:85`: "allclose:
same base point", `fr.allclose(frg)` True for the T3-SVD gauge; `test_frame_variations_format.py:504`,
`test_uniform_frame_variations_format.py:1028`: `frame.allclose(frame.orthogonalize())  # same point, possibly
different gauge`). SPEC 3.1 makes it "numerical equality of the cores". Each of these flips or loses its point:

| Site | Today | Under the SPEC |
|---|---|---|
| `test_equality_semantics.py:85` | True (same point, other gauge) | False: different cores |
| `test_frame_variations_format.py:504`, `test_uniform_frame_variations_format.py:1028` | True | True only if `orthogonalize` happens to return the same cores; `orthogonalize` also leaves the frame |
| `test_equality_semantics.py:259-271` (`frame=(fr, lambda s: T3Frame.from_t3(x * s))`) | `a.allclose(b, rtol=0.4)` False for `b` = frame of `x/2` | **True**: the frame of `x/2` has the same orthonormal cores as the frame of `x` (only the carriers scaled). The `frame` row of `test_the_reference_is_symmetric` and `test_the_default_rtol_follows_the_array_type` fails as written; it belongs to `T3BasePoint` (whose centers scale) |
| `test_equality_semantics.py:81-82, 89, 95`; `test_frame_variations_format.py:503, 506`; `test_uniform_frame_variations_format.py:1027, 1031`; `test_dispatch.py:2755` | rebuild/other point | still pass (cores equal, or different) |

This is a gap in the SPEC, not only in the tests: with `T3Frame.allclose` on cores and `T3BasePoint.allclose` on
"frames close and centers close", **no member answers today's question "same point, any gauge"** except
`bp.to_t3().allclose(other.to_t3())`. `docs/numerical_contracts.md:36` documents today's meaning.

### 3.3 The (c) sites

| Site | What it compares | Why it passes today |
|---|---|---|
| `test_dispatch.py:3385` (`test_jax_matches_numpy_smoke`) | `self.v.corewise_inner(self.w)` against `v_np.corewise_inner(w_np)`: `v` is the centers at a frame orthogonalized in jax, `v_np` the centers at a frame orthogonalized again in numpy, `w_np` the **same coordinate arrays** as `w` placed at the numpy frame | the coordinate dot of two coordinate arrays depends on the frame's gauge; it agrees only because numpy and jax run the same sweep to the same signs. The test means "jax = numpy"; a gauge-free form is `MANIFOLD.inner` of tangents projected from one ambient tensor at each frame, or comparing at one frame |
| `test_uniform_manifold.py:278-279` (`test_corewise_norm_matches_ragged`) and `:283` (`test_corewise_inner_matches_ragged`) | the coordinate norm and self-dot of the centers-as-tangent from `ut3_orthogonal_representations` against those from `t3_orthogonal_representations`, two independent orthogonalizations | not the gauge agreeing: each center, alone in its slot, is `x`, so in any orthonormal frame its norm is `‖x‖` and the total is `√(2d)·‖x‖`. It passes for a reason the test does not name. With centers no longer a tangent, the test needs a real pair of tangents at one frame (converted ragged→uniform), as `_hetero_tangents` does at `:58-70` |

Near misses, classed (b) but worth a look when rewriting: `test_uniform_frame_variations_format.py:1199-1210`
compares raw frame cores and centers of two orthogonalizations of inputs equal on their real entries (junk vs clean):
right as "the algorithm ignores padding", it also pins that junk does not change the gauge chosen. Three frame
comparisons across two code paths also compare raw cores (`test_sharing.py:895`, `test_fitting.py:1075-1076`,
`backend/test_padded_start.py:588`); each is one algorithm reaching a fixed point, so (b).

### 3.4 Tangents built from the centers (the README's wrong answer #10, in the tests)

About 50 sites build a "tangent" from the second output of an orthogonal representation, which is the centers (as a
tangent it is `2d·x`, ungauged). The script found 30 by pattern (`m6_centers_as_tangent.txt`); `_uniform_frame` in
`test_uniform_manifold.py` adds about 32 uses (`UT3Tangent(*_uniform_frame(x))`, `UT3Tangent(B, V)`).

- **Most use it as any convenient tangent** (arithmetic, reverse, copy, jit, pytree, stacking, `test_dispatch.py:91`,
  `test_ragged_sequences.py:102`, `test_fv_operations.py:82`): replace by `MANIFOLD.randn(frame)` or
  `T3Tangent(frame, coordinates)` with random coordinates. Mechanical.
- **Four assert something about the centers**: `oracle_sweeps/o1_ragged.py:76-77` and `o1_uniform.py:63-64`
  (`to_dense() == 2d·X`); `test_manifold.py:329-330` (`is_gauged()` False); `test_uniform_manifold.py:278-283` (§3.3).
  Under the design these become statements about `T3BasePoint` (`consistency_residual`, `as_tangent()`, or
  `centers / 2d` read explicitly). The same statement is in the how-do-I page (`docs/howdoi/tangent_vectors.md:101`,
  `examples/howdoi/tangent_vectors_frames.py:29`: `T3Tangent(frame_2, variations).to_dense() == 6 * X`).

### 3.5 Applying `project` to a vector

`.project(` occurs on 79 lines in 15 test files, nearly always on a random draw (`COREWISE.randn(frame)`,
`_randn_variations_at`) which is then a vector. SPEC 3.5: `project` on a vector "is not offered". Each site needs a
reading: the draw as a covector (`MANIFOLD.riesz(T3Cotangent(frame, raw))`: right for `test_manifold.py:405-418`, which
asserts the orthogonality of the removed part, and for `backend/test_uniform_fitting.py:74`), or the intent "a gauged
random tangent" (`MANIFOLD.randn(frame)`). The oracle sweeps' `gauge_project_idempotent` (`o1_ragged.py:236`,
`o1_uniform.py:148`) and `test_zero_reference.py:104-108` assert idempotence of `project` on coordinates; under the
design that is `riesz(T3Cotangent(f, riesz(g).coordinates)) == riesz(g)` or `v.gauged().gauged() == v.gauged()`.

## 4. Tests at the carriers and the boundary

### 4.1 Reading the carriers (last left core, first right core)

| Site | What it reads |
|---|---|
| `backend/test_frame_consistency.py:161-162, 181-194, 373, 388-407, 646` | `frame[3][0]` ("R is right-orthogonal: its first core" has norm `‖x‖`); perturbs `R[0]` to make the frame inconsistent |
| `test_sampling_definitions.py:863-897` | the dense reference's recurrences per site: `nu[i]` from `R[i]` for `i = 0…d−1` (reads `R[0]`), `nu_L`, `eta_D` from `L[i]` up to `L[d−1]`; start sizes from `L[d−1].shape[2]`, `R[d−1].shape[2]`, `R[0].shape[0]` |
| `test_sampling_graph.py:491-499`, `test_sampling_apply.py:173-181`, `test_sampling_corewise.py:208`, `test_sampling_entries.py:62`, `test_sampling_identities.py:87, 148, 227` | the problem `tails_one_axis()` (`test_sampling_variables.py:70`): a frame whose `L` and `R` end bonds differ, `L[-1].shape[-1] != R[-1].shape[-1]`, `L[0].shape[0] != R[0].shape[0]`; asserts that `z` closes over `rL_d` and `Jp` over `rR_d` |
| `backend/test_zero_reference.py:100-101` | `t3_to_dense((F0[0], F0[2]))` and `((F0[0], F0[3]))`: the left and right stores read as whole T3s (the zero point's) |
| `backend/test_uniform_padded_frame.py:394-408` (`test_carriers_keep_the_old_block`), `backend/test_padded_frame.py:198-218` | the carriers of a padded frame keep the old content and are zero on new indices |
| `test_frame_variations_format.py:546-549` | orthonormality checked for `L[0…d−2]` and `R[1…d−1]`: the carriers skipped |
| `test_frame_variations_format.py:132-133`, `:418` | hand-made frames: an inconsistent right chain built from `R[0]`; "tails in both stores" |
| `test_uniform_frame_variations_format.py:1059`, `backend/test_ranks.py:467` | left ranks rebuilt as `d+1` from the cores plus `left_tt_cores[-1].shape[-1]` |
| `backend/test_tv_operations.py:129-132, 141-160` | vertical (pure-gauge) directions built with `L[i]`, `R[i + 1]`; the frozen pre-S7b residual zips `left_tt_cores[:-1]` with `tt_variations[:-1]` |
| `backend/test_curvature.py:174-196` | `Ts[i]` shaped `(L[i].shape[-1], R[i + 1].shape[-3])` |

### 4.2 Frames and tangents with boundary ranks above 1

- **Engine tests on frames with tails**: `tails_one_axis` and the `'tails'` problems of `test_sampling_definitions.py:315`,
  `test_sampling_uniform.py:63` ("tails at both ends of L"), `test_sampling_stacks.py:54`, `test_engine_data_space.py`
  (`PROBLEMS[1]`). Under the rule "a frame's boundary bonds have rank 1" these frames are structurally invalid. **A
  decision is needed** (§5 of this report's gaps): drop the tails from the manifold kind's tests and keep them on the
  corewise kind, or keep a test that such a frame is refused.
- `backend/test_frame_consistency.py` fixtures `(2, 3, 2, 3)`, `(2, 3)` at `d = 1`, `(3, 2, 4, 2, 2)`, through
  `library_frame(..., squash_tails=False)` (`:94-98`, `:144`, `:159`).
- `test_frame_variations_format.py:551-567` (`test_orthogonal_representations_squash_tails_flag`): the only test of
  `squash_tails=False` on an orthogonal representation; it leaves with the flag.
- The corewise Hessian cases with tails (`backend/test_curvature.py:467`, `:687-688`, `:762`) are on core space and stay.
- **None** of these exercises the uniform layer's tangents with tails. The README's wrong answers would not have been
  caught: every `include_shift` test uses boundary rank 1 (`test_uniform_manifold.py:597-607, 767, 1053`,
  `test_sharing.py:1877-1882`, `test_manifold.py:711, 786-794`); no test calls `ut3_orthogonal_representations(squash_tails=False)`;
  the uniform curvature structures have boundary rank 1 (so the lift's last-slot pass-through `(0, 0)` is not seen);
  no test adds tangents at `x` and `2x`.

### 4.3 `include_shift`, `squash_tails=`, `d = 1`

- `include_shift`: 13 lines, 4 files (listed above); also `backend/test_optimizers.py:255, 605` (`include_shift=False`
  in a dense helper: drop the keyword). Each `True` becomes `(x.as_tangent() + v).to_t3()`, which needs the base
  point in hand where today only the frame is.
- `d = 1`, ragged: `test_manifold.py:96` (in every structure loop), `:1005-1030` (`TestD1Degenerate`),
  `test_frame_variations_format.py:70, 287`, `test_sharing.py:27`, `backend/test_frame_consistency.py:46-47`,
  `backend/test_padded_frame.py:230, 293, 344, 528, 563-565, 691`, `backend/test_padded_start.py:153`,
  `test_fitting.py:1474`, `backend/test_optimizers.py:2589`. At `d = 1` the new left and right stores are empty.
- `d = 1`, uniform: `backend/test_uniform_padded_frame.py:85-86`, `backend/test_uniform_curvature.py:78, 699, 893-898`,
  and **`test_uniform_manifold.py:654-667` (`test_d1_not_implemented`), which pins the `NotImplementedError` of
  `utv_to_ut3` at `d = 1`** (the README's wrong answer) with a hand-made `d = 1` frame holding one left and one right
  slice. Under the design those slices do not exist; whether `d = 1` raises is question T3 of the README.

### 4.4 Indexing hazards in the tests

A tighter regex (frame stores indexed by `[2]`/`[3]`, `left_tt_cores[`, `right_tt_cores[`, `L[...]`/`R[...]` with
`-1`, `0`, `d`, `i`, `i±1`, and `range(1, d)` / `range(d − 1)`) finds **186 lines in 35 files**; most are real. The
largest: `test_sampling_definitions.py` 33, `backend/test_curvature.py` 26, `backend/test_frame_consistency.py` 15,
`test_sharing.py` 9, `test_dispatch.py` 9, `test_frame_variations_format.py` 8, `backend/test_padded_frame.py` 7,
`backend/test_uniform_padded_frame.py` 7, `test_uniform_frame_variations_format.py` 6, `backend/test_uniform_curvature.py` 6,
`test_sampling_typed.py` 5, `backend/test_tv_operations.py` 5, `_generic_twin.py` 4, `test_sampling_graph.py` 4.
The patterns: `R[i + 1]` for `i < d−1` → `R[i]`; `R[i]` at site `i` for all `i` (includes `R[0]`) → `R[i − 1]` for
`i ≥ 1` and the boundary at `i = 0`; `L[d−1]` → the last TT center; `left_tt_cores[:-1]` zipped with a length-`d`
store → no slice; `range(1, d)` over `R` → `range(d − 1)`; ranks rebuilt as `d+1` long → `d − 1`. **49 direct
`T3Frame(`/`UT3Frame(` constructions** in 13 files build `d`-long stores by hand (`test_uniform_frame_variations_format.py` 15,
`test_frame_variations_format.py` 10, `test_uniform_manifold.py` 5, `test_sampling_functions.py` 4, `test_manifold.py` 4).

## 5. Examples and docs

### 5.1 Examples (14 programs)

| Program | Uses | Changes |
|---|---|---|
| `fit_hilbert_from_apply_derivatives.py`, `..._flat.py` | `t3_orthogonal_representations(X)` for the frame, `T3Tangent.apply_transpose(frame, ...)`, `MANIFOLD.project(...)`, `g.corewise_inner(g)`, `MANIFOLD.retract(-alpha * g)` | the frame from `MANIFOLD.base_point(X)`; `frame.apply_transpose(...)` (a cotangent); `MANIFOLD.riesz(...)`; `coordinate_dot`; `retract(bp, ...)`. A faithful match to the design's types; the prose ("`Pi = MANIFOLD.project` gauges it") is rewritten |
| `fit_hilbert_tensor_newton_cg.py`, `fit_varied_rank_tensor_newton_cg.py` | a hand-written CG over `T3Tangent` with `corewise_inner`/`corewise_norm`, `T3Tangent.zeros(frame)`, `MANIFOLD.retract(alpha * p)`, `model.frame` | `coordinate_dot`; `retract` needs the base point (from the model); depends on whether `model.gradient` is a tangent or a cotangent (gap) |
| `fit_hilbert_uniform_newton_cg.py`, `..._probe_derivatives_newton_cg.py` | `UNIFORM_MANIFOLD` (the program's point is "the two marked lines differ") | `MANIFOLD` serves both: the program's message becomes "only the start point differs" |
| `fit_shared_factors_jetted_probes.py` | `shared_manifold(SHARING)` | `shared(MANIFOLD, SHARING)` |
| `fit_hilbert_from_entries_lbfgs.py`, `fit_hilbert_from_probes_adam.py`, `..._optax.py` | `COREWISE`; prose about `t3_orthogonal_representations` and `COREWISE.project` | prose only |
| the other four | nothing redesigned | none |

### 5.2 How-do-I pages and programs (checked by running: `docs/howdoi/check_howdoi.py` runs each program, compares it with the page, and compares printed output)

**79 of the 145 programs** and **20 of the 21 pages** use a redesigned name (counting `T3Tangent`, `T3Frame`,
`MANIFOLD`, `COREWISE` and the backend's frames, which all change shape or signature). Every changed program changes
its page's code block and its printed output (`--update` regenerates both). Programs by page: tangent_vectors 8,
outside_tools 7, safety 7, checking 6, weights 6, reproducible 5, arithmetic 4, create 4, errors 4, orthogonalize 4,
ranks 4, shared_factors 4, stacking 4, marginals 3, modes 3, ragged_uniform 3, numpy_jax 2, rounding 1.

| Page | What it does with them | What changes |
|---|---|---|
| `tangent_vectors.md` (1,008 lines; 412 hits) | the page for this design: frames (`T3Frame.from_t3`, `frame.to_t3()`, the `6 * X` check from the centers), make tangents, "Project or project oblique", "What safe mode checks" (gauged precondition), retract/transport, the two geometries, uniform tangents, two backend sections on `(D, U, L, R)` with `d` cores and the carriers | rewrite: base point, coordinates, cotangent, `riesz`/`gauged`, `retract(x, v)`, `d − 1` stores |
| `weights.md` (396), `ragged_uniform.md` (181, of which the weights part), `docs/weighting.md`, `docs/contributor/weighted_internals.md` | frame weights, `absorb_weights`, `weighted_norm`/`inner` | move with the experimental folder; `ragged_uniform.md` loses its weights section and `UT3Variations` |
| `checking.md` (146) | "Compare two tangent vectors" (`:322-345`): `allclose` and `corewise_equal` "work as for T3s"; backend sections on ragged and uniform variations | `allclose` compares vectors (gauged); `corewise_equal` leaves tangents; the example still prints the same |
| `reproducible.md` (146) | `frame.corewise_equal`, `u.corewise_equal`, `T3Tangent.load(...).corewise_equal(u)`; `orthogonal_representations` | `np.array_equal` on `.data` |
| `create.md` (165) | constructing `T3Variations`, `UT3Variations`, tangents | coordinates as plain tuples |
| `errors.md` (158) | error messages from `MANIFOLD.frame(...)`, `T3Variations` | messages and calls change; outputs regenerate |
| `orthogonalize.md` (161) | `t3_orthogonal_representations` (34), `T3Frame.from_t3`, frame `left_tt_cores` | returns a base point; `d − 1` cores |
| `shared_factors.md` (167) | `SharedGeometry` (25), `shared_manifold`, `.project(` | `shared(MANIFOLD, s)`, `riesz` |
| `outside_tools.md` (218), `stacking.md`, `arithmetic.md`, `safety.md`, `numpy_jax.md`, `ranks.md`, `modes.md`, `marginals.md` | `UNIFORM_MANIFOLD`, `.frame(`, `corewise_inner`, `project_oblique`, `T3Variations`, `include_shift` | renames; `arithmetic.md` has 5 `include_shift` |
| `rounding.md`, `tensor_trains.md`, `compress.md`, `index.md` | almost only the T3 `squash_tails` and `corewise_equal` (unchanged) | one `include_shift` in `rounding.md`; otherwise none |

### 5.3 Other docs pages

| Page | What changes |
|---|---|
| **`frame_variations.md`** | Its section "`d` cores, `d+1` bonds — and the carriers `L(d-1)`, `R0`" (`:33-54`) documents the design being replaced and argues for it ("practicality won"); its diagram (`:13-17`) labels right cores by site (`R1`, `R2`), while the design indexes `R[e]` at site `e + 1` (they become `R0`, `R1`); its claim that `corewise_inner` of gauged variations is the HS inner product stands but moves to `coordinate_dot`; it also still cites the T4S paper (`:59`). The page needs rewriting, not editing |
| `sampling_variables.md` | its legs table (`:34-35`) and every recurrence (`:164-198`) index `L[i]`, `R[i]` by site `i = 0…d−1`, and "the base point is `(D, L)`" (`:38`). With `R[e]` at site `e+1` and `L[d−1]` gone, 22 index sites change. The page is checked against the engine by `test_sampling_typed.py::TestTheLegs` |
| `glossary.md` (120 hits) | entries for variations, carriers, frame, base point, `SharedGeometry`, `include_shift`, `corewise_equal` |
| `numerical_contracts.md`, `contributor/numerical_contract_catalog.md` | the gauged precondition of `inner`/`norm` and the recorded scale (`:54-81`), frame `allclose` = "same base point" (`:36`), the `corewise_inner` rows (`:138-139`) |
| `batching_and_stacking.md` (88) | `T3Variations` (11), "K is recovered where variations meet a frame" |
| `transposes.md`, `entries_apply_probe.md` | the transposes on the tangent returning a tangent (now on the frame, a cotangent); `project` as the Riesz map |
| `api_reference.rst`, `user_guide.rst`, `getting_started.rst`, `naming_conventions.md`, `fitting_and_optimization.md`, `sharing.md`, `rank_continuation.md`, `aligned_padded_frame.md`, `uniform_masks_vs_ranks.md` | names and listings |
| contributor: `padded_frame_internals.md` (carriers), `curvature_internals.md`, `uniform_pytree_composition.md` (`UT3VariationsMasks`), `uniform_polymorphism.md`, `sharing_internals.md`, `parameters_not_closures.md` (`SharedGeometry` as its example), `precompute_and_caching.md`, `doctest_style.md` (an `include_shift` example), `howdoi_pages.md` | small edits each |
| `release_notes.md` | history: leave, add an entry |

## 6. The dry port (`dev/dry_port_t3polynomial/`)

It touches none of the redesigned objects directly: it replaces T3Polynomial's `_newton_fit` and calls
`newton_cg(tpf._geometry(backend, sharing), oracle, batch, X0, ...)`. Through T3Polynomial's own `_geometry` it relies
on **`MANIFOLD`, `UNIFORM_MANIFOLD` and `shared_geometry.shared`** (NOTES.md:57-58). Under the design
`UNIFORM_MANIFOLD` leaves (T3Polynomial's `'uniform'` branch must pass `MANIFOLD`), and `shared(geometry, sharing)`
keeps its name and call but returns the geometry class, not `SharedGeometry`; its module home is not stated in the
SPEC. The stats keys it reads (`start_frame` is a string label, `start_movements`) and `padded_from` are not touched.
T3Polynomial's scripts were never converted (NOTES.md "Not done"); they are out of reach here.

## 7. Rough size

| | Count |
|---|---|
| test files with a redesigned name | 72 of 87 |
| test functions containing one (upper bound: includes any `fv_*`/`tv_*` call) | 984 of 2,085 (18,800 of 37,000 lines in test bodies) |
| distinct test lines naming a redesigned member | about 2,270 |
| how-do-I programs / pages | 79 of 145 / 20 of 21 |
| other docs pages | about 40, of which `frame_variations.md`, `sampling_variables.md`, `glossary.md`, `numerical_contracts.md` need thought |
| examples | 9 of 14 |

**Mechanical** (how inputs are built; about 1,700 test lines): the renames (`UNIFORM_*` → `MANIFOLD`/`COREWISE`,
`shared_manifold(s)` → `shared(MANIFOLD, s)`, `corewise_inner`/`norm` → `coordinate_dot`/`norm`, `.frame(x)` →
`.base_point(x)`, `Vc=` → `centers=`), `T3Variations(...)` → plain tuples, the orthogonal representations' return
type, the transposes moved to the frame, centers-as-tangent replaced by a random tangent (about 45 of the 50), the
typed corewise methods, and the how-do-I programs (then `check_howdoi.py --update`).

**Needs a decision about what the test means:**

1. Frame `allclose` (§3.2): 13 sites, and the missing "same point, any gauge" member.
2. `project` on a vector (§3.5): 79 lines in 15 files, each read as covector (`riesz`) or "a gauged random tangent".
3. The three (c) sites and four centers-meaning sites (§3.3-3.4).
4. `backend/test_frame_consistency.py` (39 tests, 809 lines): the frame residual has no definition without carriers;
   the centers residual moves to `T3BasePoint`; the tails fixtures are invalid frames.
5. Engine tests on frames with tails (`tails_one_axis` and the `'tails'` problems; about 10 test files): invalid
   frames under the boundary rule.
6. The equality file `test_equality_semantics.py` (15 tests) and the `allclose` tests of `T3Variations`.
7. `include_shift` (13 lines) and `squash_tails=` on orthogonal representations (2 tests): need the base point in hand.
8. `test_d1_not_implemented` (README question T3).
9. Deleted with their features, no thought needed: the recorded gauge scale (about 26 tests, 450 lines in
   `test_manifold.py:1136-1280`, `test_uniform_manifold.py:1395-1580`, `backend/test_tv_operations.py:141-216`);
   `corewise_equal` on frames/tangents/variations; `UT3VariationsMasks`. Moved: the edge-weights tests
   (`test_weighted.py` 25 + `test_uniform_weighted.py` 37 functions, 1,362 lines; `test_weighted.py` also tests
   `T3Weights` on T3s, whose fate SPEC §9 does not name).
10. The indexing hazards (§4.4): 186 lines in 35 files and 49 hand-built frames. Mechanical in kind, but the
    maintainer's stated main worry; each wants reading against its site.

## Gaps and conflicts found from this side

1. **"Same point, any gauge" has no member.** Today `T3Frame.allclose` answers it; SPEC 3.1 moves `allclose` to core
   equality and 3.2 makes `T3BasePoint.allclose` "frames close and centers close" (gauge-dependent). Options: (a)
   `T3BasePoint.allclose` compares the represented tensors (`to_t3().allclose`), and frame equality stays on the
   frame; (b) leave it to users as the one-liner. I lean to (a): it matches what `TuckerTensorTrain.allclose` means,
   and the old tests read naturally against it.
2. **The engine's tails tests conflict with the boundary rule** for the manifold kind (§4.2). Options: restrict them
   to the corewise kind; or keep one test that a frame with boundary bonds above 1 is refused. Both, I think.
3. **What `LocalModel.gradient` and `gn_hessian(p)` return** (tangent after the Riesz map, as today `Π Jᵀ r`, or
   cotangent) is not stated; `test_fitting.py`, the two hand-written Newton-CG examples and the how-do-I `outside_tools`
   programs depend on it.
4. **`retract(x, v)` needs the base point** where tests and examples today hold only a frame (`MANIFOLD.retract(v)`,
   131 uses). The design implies the model or caller carries a `T3BasePoint`; how a `LocalModel` exposes it is not
   stated.
5. **Notation for `R`**: docs label right cores by site (`R1…R(d−1)` in `frame_variations.md`, `R[i]` at site `i` in
   `sampling_variables.md`); SPEC indexes `R[e]` at site `e + 1`. The docs need one convention stated once (the
   glossary), or the diagrams will contradict the code.
6. **`shared`'s home**: the dry port and T3Polynomial import `shared_geometry.shared`; SPEC 3.5 names `shared` but not
   its module, and `shared_geometry.py` holds `SharedGeometry`, which leaves.
