# Lane N: bitwise and padding census

Repo `/home/nick/repos/T3Toolbox`, branch `graded-messages`, commit 27b9341b. Census only; classifications are by surrounding lines, heuristics noted. Scripts and CSVs are beside this file in `/tmp/claude-1000/s/525195514197/scratchpad/survey/`.

## Summary

### Part 1: bitwise

| Area | Pattern hits (lines x pattern) | Notes |
|---|---|---|
| `t3toolbox/**/*.py` | 211 (35 files); 27 are code, the rest comments/docstrings/doctests | Heaviest: `backend/base/linalg.py` 39, `backend/algebra/sharing.py` 14, `backend/base/common.py` 13, `tucker_tensor_train.py` 12, `uniform_frame_variations_format.py` 12, `uniform_tucker_tensor_train.py` 11 |
| `tests/**/*.py` | 838 (58 files) | `array_equal` 460, `bitwise` 133, `identical` 46, `bit for bit` 42, `== 0.0` 40, `atol=0` 37, `deterministic` 18, `tobytes` 16, `assert_array_equal` 15 |
| `docs/**/*.md` | 162 (38 files) | Heaviest: `howdoi/weights.md` 22 (mostly `atol=0.0` in examples), `contributor/curvature_internals.md` 12, `contributor/verification_records.md` 11, `howdoi/reproducible.md` 11 |

Library code hits (27 lines): A (int/bool structure) 21; B (float exactness) 5; D (unclear) 1. Plus 3 seeded-stream sites (C) found by a separate search for `RandomState`/`default_rng`. Comment-only and docstring hits are far more numerous than code: the bitwise intent mostly lives in text, and the code that serves it is spread over sign-fixed QR, copying old blocks, drift-form means, and dispatch to the literal unshared sweep (listed below).

Test `array_equal`-family calls (ast-based, 508 calls: 468 `array_equal`, 15 `assert_array_equal`, 25 `tobytes`): A (int/bool) 97, B (float values) 411 by a keyword heuristic on the operand text. Reading 32 sampled B rows, 26 were floats and 6 were int/bool (masks, index arrays, `residual > tol`), so true B is about 80% of 411, i.e. roughly 330.

### Part 2: padding

| Module | S | M | Z | I | C | F | O | total |
|---|---|---|---|---|---|---|---|---|
| backend/algebra | 0 | 0 | 56 | 37 | 0 | 4 | 8 | 105 |
| backend/base | 3 | 3 | 5 | 4 | 1 | 0 | 0 | 16 |
| backend/optimization | 2 | 0 | 3 | 2 | 0 | 0 | 2 | 9 |
| backend/sampling | 1 | 0 | 9 | 2 | 2 | 0 | 3 | 17 |
| frontend | 1 | 0 | 8 | 13 | 6 | 0 | 2 | 30 |
| **all** | 7 | 3 | 81 | 58 | 9 | 4 | 15 | 177 |

Classes: S select with `where(mask,...)`; M multiply by mask; Z zero/clean a result; I zero/clean an input on entry; C check about padding; F nan/inf handling; O other. Class is by role where the role is evident (an assignment to a name that is returned = Z; a mask applied in the first four statements of a function = I), otherwise by syntax. "O" for helper calls means role not determined by the heuristic (mask applied mid-body).

The table has 177 sites: 42 direct sites (where/multiply/isfinite) and 135 call sites of masking helpers (`ut3_apply_masks` 24, `ufv_apply_frame_masks` 17, `ufv_apply_variations_masks` 14, `_selected` 11, etc.). Direct `where(mask, ...)` is rare (74 `where(` in the whole library, about 25 on masks); most masking goes through `ut3_apply_masks` / `ufv_apply_*_masks` / `_select_real_slots` / `_selected`. C is almost empty: nothing checks the contents of padding (the 9 C rows are structural: padded width, or `jets.py:495` which requires padding finite). The 14 `math.isfinite` hits in `optimizers.py`/`optimizer_display.py`/`ranks.py` are scalar numerics unrelated to padding and are excluded from the F counts.

Note: "pad" in many names (`padded_frame`, `ut3_pad_ranks`, `padded_start`) means rank/mode padding (a rank-continuation concept), not padding contents; those are not sites.

Tests: 100 tests concern padding contents (names or bodies); 92 involve garbage/junk/dirty/poison in inputs ("changes nothing" or "robust"), 21 check output padding is exactly zero, 5 involve nan/inf. Concentrated in `tests/backend/test_uniform_curvature.py` 13, `test_uniform_manifold.py` 10, `test_uniform_frame_variations_format.py` 9, `test_packed_frontend.py` 8, `test_uniform_probing.py` 8.

Spot check: 15 random Part 2 rows were read; 12 classifications held, 3 were wrong (a mask on a held value mid-body labelled O, should be I; `fitting.py:460` labelled I, is Z; `ut3_constructors.py:106` labelled O, is Z). The first two were fixed by hand and the heuristic was improved (assigned name later returned = Z); the third class of miss (mid-body I) remains in the 12 O call rows. For Part 1, 8 of 8 code rows read in context held (ranks 474/570, uniform_padded_frames 196/1013/1018, geometry 1040, ufv 791, common 661, linalg 563/722).

---
## Part 1 detail

### 1a. Library code hits (not docstrings)

Classes: A int/bool structure (legitimate); B float result made bitwise reproducible/equal; C seeded stream; D unclear.

| file:line | line | class | note |
|---|---|---|---|
| backend/algebra/ranks.py:121 | `if not np.array_equal(np.asarray(tucker_ranks[group[0]]), ...jj)` | A | sharing groups must have equal integer ranks |
| backend/algebra/ranks.py:570 | `np.array_equal(np.asarray(arr[group[0]]), np.asarray(arr[jj]))` | A | equal rank / cap ints within a group |
| backend/algebra/ranks.py:474 | `np.array_equal(...tucker_singular_values[group[0]]), ...[jj])` | B | requires group modes to carry the exactly identical float spectrum (raises otherwise); avoids a tolerance |
| backend/algebra/sharing.py:917 | `np.array_equal(tucker_mask[group[0]], tucker_mask[jj])` | A | masks equal in group |
| backend/algebra/ufv_operations.py:487 | `all(np.array_equal(a, b) for a, b in zip(packed[5], masks))` | A | masks |
| backend/algebra/ufv_operations.py:791 | `np.array_equal(a_bcast, b)` | A | weight masks vs variation masks |
| backend/algebra/uniform_padded_frames.py:196 | `np.array_equal(have, want)` | A | host int rank counts |
| backend/algebra/uniform_padded_frames.py:225 | `np.array_equal(mD0[i], mD0[group[0]]) ...` | A | masks/ranks in a group |
| backend/algebra/uniform_padded_frames.py:657 | `np.array_equal(c, w) for c, w in zip(counts, layout)` | A | counts |
| backend/algebra/uniform_padded_frames.py:680-681 | `np.array_equal(old[0][i], old[0][f]) and ... mD[i,...,:Na]` | A | rank stores and masks |
| backend/algebra/uniform_padded_frames.py:1013 | `np.array_equal(s, o) for s, o in zip(target_stores, old)` | A | rank stores; skip work when nothing to complete |
| backend/algebra/uniform_padded_frames.py:1018 | `np.array_equal(np.broadcast_to(w, t.shape), t)` | A | rank stores |
| backend/algebra/ut3_operations.py:267-268 | `np.array_equal(weight_tucker_mask, tucker_edge_mask) and ...` | A | masks |
| backend/base/common.py:622 | `m.tobytes()` in ValueHashedMasks key | A | hash/eq of host masks for the jit cache key |
| backend/base/common.py:661 | `v.tobytes()` in `_value_key` | A | hash of host array fields (masks) by value; jit cache key |
| backend/base/corewise.py:442-443 | `bool(np.array_equal(x, y))` / `..._selected(x, mask)...` | B | `corewise_equal`: a public bitwise equality of float cores, optionally on real slots only |
| backend/base/linalg.py:563 | `Q * np.where(d == 0.0, 1.0, d)` after QR of `default_rng(0)` matrix | B+C | sign-fixed Haar sketch, fixed seed, cached, "keeps pad_safe_svd deterministic (same input -> same output, across calls and processes)" |
| backend/base/linalg.py:722 | `V_mk * xnp.where(d_k == 0.0, 1.0, d_k)` (sign of diag R) | B | sign fix of V so the SVD completion is unique/deterministic |
| backend/base/linalg.py:698 | `c = 4.0 * normA + (normA == 0.0)` | D | zero-norm guard for a pin scale; numerical, not bitwise |
| backend/optimization/geometry.py:821 | `np.array_equal(tucker_ranks, np.asarray(min_tucker)) ...` | A | ranks |
| backend/optimization/geometry.py:1040 | `np.array_equal(got, want)` (var masks) | A | masks |
| backend/optimization/geometry.py:1044 | `np.array_equal(bond, ...prefix_mask...)` | A | boundary bond mask |
| uniform_frame_variations_format.py:1094 | `np.array_equal(a_bcast, b)` | A | frame vs variation rank masks |
| uniform_frame_variations_format.py:1510 | `np.array_equal(weight_mask, frame_mask)` | A | masks |

Seeded random streams (C), found by searching `RandomState`/`default_rng`/`np.random`:

| file:line | line | class | note |
|---|---|---|---|
| backend/algebra/fv_operations.py:622-624 | `np.random.RandomState([seed, key]).standard_normal((n, N))`; QR; `np.where(np.diag(R) >= 0, 1.0, -1.0)` | C+B | keyed legacy stream, rank-independent and nested "by construction" so other modes stay bit-identical when one rank changes; sign-fixed QR makes the result unique given G |
| backend/algebra/padded_frames.py:172 | `np.random.RandomState([seed, _SEED_TAGS[store], key]).standard_normal((w + k, p))[w:]` | C | slot-indexed seed rows; same rows for any k |
| backend/base/linalg.py:561 | `np.random.default_rng(0).standard_normal((M, M))` | C | fixed sketch |
| backend/base/linalg.py:935,1087 | `xnp.where(diag >= 0, 1.0, -1.0)` after Householder QR | B | sign rule of `pinned_completion` (same as `_haar_rows`): "sign-fixed" so columns are unique |
| backend/optimization/optimizers.py:1246,1298; optimizers.py:210,235 | `rng,  # np.random.Generator -- passed to the draw each step` | C | user-supplied generator |

### 1b. Library comments that describe code written for bitwise equality (class B unless noted)

| file:line | comment text (trimmed) | what the code does |
|---|---|---|
| backend/algebra/fv_conversions.py:196 | "stays bitwise-clean and every downstream pad-safe SVD sees genuinely zero padding" | zeroes completion columns with `out_mask` so padding is exactly zero (this is padding, Part 2) |
| backend/algebra/fv_operations.py:618,624 | "Haar-distributed, sign-fixed" / "sign-fixed: unique given G" | sign-fixed QR |
| backend/algebra/padded_frames.py:294,295,603 | "the old rows bitwise, then the seeded completion" | copies the old block into leading slots instead of recomputing it |
| backend/algebra/sharing.py:366 | "mean = B_ref + mean(B_i - B_ref) ... an exactly-tied group is a bitwise fixed point ... the plain (sum B_i)/k rounds twice and perturbs the last ulp" | drift-form mean chosen to avoid a last-ulp change |
| backend/algebra/t3_svd.py:98,340; ut3_svd.py:89 | "fall through to the literal unshared sweep (bit-identical)" | trivial sharing partition dispatches to the unshared code path so results are bit-identical |
| backend/algebra/t3_svd.py:228-229 | "Insurance: ... per-mode orthogonalization of bit-identical tied factors is bit-identical" | re-ties factors by assigning the same array object |
| backend/algebra/uniform_padded_frames.py:123 | "junk bitwise zero" | completion with exactly zero junk (padding) |
| backend/base/linalg.py:571,573,692,696,709,715 | "first q columns bitwise zero on padded rows", "bitwise split", "surplus rows bitwise zero" | pad_safe_svd machinery (padding, Part 2); `docs` claim "no rank tolerance is used anywhere" |
| backend/base/linalg.py:861,1010 | "sign-fixed", "bitwise 0 on junk" | pinned completion |
| tucker_tensor_train.py:1308 | "exact on tied input (drift-form mean returns the reference bitwise)" | calls `t3_tie_tucker_factors` |
| shared_geometry.py:323 | "already identical and `t3_tie_tucker_factors` is a bitwise fixed point" | relies on the drift-form mean |

### 1c. Promises of a bitwise property in docstrings / signature comments (library contract)

Excluding doctests. Full machine list (90 docstring + 23 comment + 6 doctest lines) is `p1_lib_text_promises.csv`. Sentences that promise a bitwise property as part of a contract:

| file:line | sentence |
|---|---|
| backend/algebra/fv_operations.py:662 | size leaves every other mode's factor bit-identical. |
| backend/algebra/fv_operations.py:676 | the QR is reproducible to ~1e-15 across BLAS builds. (a tolerance, not bitwise) |
| backend/algebra/padded_frames.py:271 | Every frame the alignment makes keeps the old frame bitwise in its leading slots, and the old point has zero ... |
| backend/algebra/padded_frames.py:294-295,603 | the old rows/block bitwise, then the seeded completion (return comments) |
| backend/algebra/sharing.py:323,406,425 | exactly-tied group is a **bitwise fixed point** for any group size; re-tying is a bitwise fixed point |
| backend/algebra/sharing.py:658 | projection, bit for bit the filter it always used |
| backend/algebra/sharing.py:827 | in the drift form (`ref + mean of differences`) so an exactly-tied group is a bitwise [fixed point] |
| backend/algebra/sharing.py:1037 | the real blocks are untouched, bit for bit |
| backend/algebra/t3_svd.py:75; ut3_svd.py:71; tucker_tensor_train.py:4350 | trivial partitions dispatch to the literal unshared sweep (bit-identical) |
| backend/algebra/tt_orthogonalization.py:45,76; ut3_orthogonalization.py:109 | output chain is bitwise-clean (padding) |
| backend/algebra/tv_operations.py:232 | [D_g; Ddot] are exactly equal across the group |
| backend/algebra/ufv_operations.py:677 | The per-mode fields are `ufv_lift_factors`'s, bit for bit |
| backend/base/common.py:556,572,877 | `corewise_equal` bitwise equality of the stored representation; `_select_real_slots`: real slots returned bitwise unchanged |
| backend/base/corewise.py:425 | "Bitwise equality of two array trees" |
| backend/base/linalg.py:559 | pad_safe_svd deterministic (same input -> same output, across calls and processes) |
| backend/base/linalg.py:589-590,613,645,1014,1021,1032 | `U[..., :q]` **bitwise** zero on padded rows ... (exact `== 0.0`, not small); "no rank tolerance"; "bitwise-zero guarantees rest on Householder-QR semantics" |
| backend/base/linalg.py:742 | retraction uses exactly this, bit for bit what it always computed |
| backend/base/linalg.py:871,954 | deterministic for a given backend / input |
| backend/optimization/geometry.py:444,449,999 | `timing=False`, bitwise; old frame bitwise in its leading slots |
| backend/optimization/geometry.py:555 | a bitwise no-op on [tied input] |
| backend/optimization/optimizers.py:1376,1422 | With `radius = inf` ... the plain CG body's, bit for bit (on eager numpy) |
| backend/optimization/optimizers.py:2001,2095 | Gauss-Newton model's bit for bit; `switch_tau=0` run is the Gauss-Newton run bit for bit |
| optimizers.py:494,538 | same; `x` and every other `stats` field are bitwise the untimed run's |
| backend/sampling/utv_sampling.py:20,108 | the real block is unchanged bit for bit (re-mask) |
| frame_variations_format.py:718,1114,1509; tucker_tensor_train.py:2279,5076; uniform_frame_variations_format.py:373,730,1424; uniform_manifold.py:288; manifold.py:463; uniform_tucker_tensor_train.py:296,702,1714 | `corewise_equal`: "Bitwise equality of the stored ..." (public API whose contract is bitwise equality) |
| frame_variations_format.py:1813 | The old slots are bitwise `x_old`'s frame |
| shared_geometry.py:178 | An already-tied point is a bitwise fixed point |

### 1d. Docs: promises and counts

Counts by file are in `p1_docs_counts_by_file.csv` (38 files). Sentences that promise bitwise properties:

| file:line | sentence |
|---|---|
| docs/numerical_contracts.md:39 | `a.corewise_equal(b)` -- bitwise equality of the stored representation |
| docs/howdoi/checking.md:9,166 | `corewise_equal` (the stored arrays, bit for bit); stored arrays are identical, bit for bit |
| docs/howdoi/reproducible.md:35 | The same seed gives the same cores, bit for bit |
| docs/howdoi/ragged_uniform.md:51 | The round trip returns the same cores, bit for bit |
| docs/howdoi/ranks.md:301 | `np.array_equal(F.down_tucker_cores[0][:3], old.down_tucker_cores[0])  # the old frame, bitwise` |
| docs/aligned_padded_frame.md:24 | (keeps old frame) bitwise, and fills the new slots with an orthonormal completion |
| docs/contributor/padded_frame_internals.md:32 | A padded frame has the old frame bitwise in the leading slots of each store |
| docs/glossary.md:119,317,322 | pad-safe svd: bitwise zero on padding, with no rank tolerance; padded frame keeps `x_old`'s frame bitwise |
| docs/contributor/curvature_internals.md:20,48,131,145,193,238,286 | "what must stay bit-identical"; `eps=None` is the tied solve's filter, bit for bit; Gauss-Newton one bit for bit; plain CG bit for bit on eager numpy |
| docs/contributor/contractions_internals.md:115,193 | split invariance: all valid splits give bitwise-identical results (tested by `TestSplitInvariance`) |
| docs/contributor/sharing_internals.md:67,76 | means in drift form so an exactly tied group is a bitwise fixed point; interlaced sweep, bit for bit |
| docs/contributor/uniform_svd_prefix_orthogonalization.md:74 | keeps the completion on the real rows bitwise |
| docs/contributor/verification_records.md:41,45,67,92,158,240 | records: entries == apply at one-hot "bitwise"; finite garbage "bitwise"; "junk bitwise zero"; `switch_tau=0` bitwise equal |
| docs/fitting_and_optimization.md:186,317-320,671,981 | gradient bit for bit; frontend twin verified bit-identical except hvp (agree to ~1e-12, not bitwise); `stats` fields bitwise the untimed run's; `switch_tau=0` Gauss-Newton bit for bit |
| docs/release_notes.md:76,92,197,206 | Every number is bit-identical, seeded starts included; `newton_cg` without new keywords returns bit-identical `stats`; old behaviour bit for bit |
| docs/sharing.md:58 | trivial partition (bit-identical) |
| docs/uniform_equivalence_contract.md:67,81,86 | "Until 2026-08 the uniform frame happened to match ragged bitwise"; "still fully deterministic: the same input always produces the same frame" |
| docs/contributor/deferred_and_rejected.md:155,164 | BLAS path not bit-identical (one ULP); float32 fit leaves float64 bit for bit |

### 1e. Tests

Counts by file: `p1_tests_counts_by_file.csv` (all patterns, 58 files) and `p1_tests_arrayequal_counts_by_file.csv` (A/B split, 51 files). Top files for `array_equal`-family calls (A int/bool / B float, heuristic):

| file | A | B |
|---|---|---|
| test_uniform_frame_variations_format.py | 15 | 15 |
| test_uniform_manifold.py | 14 | 16 |
| backend/test_curvature.py | 2 | 27 |
| test_sampling_definitions.py | 7 | 21 |
| backend/test_uniform_curvature.py | 2 | 23 |
| test_sharing.py | 3 | 21 |
| backend/test_uniform_padded_frame.py | 2 | 21 |
| test_uniform_weighted.py | 6 | 13 |
| backend/test_frame_consistency.py | 2 | 16 |
| backend/test_padded_frame.py | 5 | 13 |
| test_uniform_tucker_tensor_train.py | 18 | 0 |
| test_packed_frontend.py | 3 | 13 |
| test_dispatch.py | 1 | 14 |
| test_optimizers_frontend.py | 0 | 14 |
| test_jets.py | 0 | 12 |

Twenty representative (B) cases (floating-point values compared exactly; full list `p1_tests_arrayequal.csv`):

| file:line | test | line |
|---|---|---|
| backend/test_linalg.py:209 | test_deterministic | `np.array_equal(U1, U2) and np.array_equal(s1, s2) and np.array_equal(Vt1, Vt2)` (pad_safe_svd twice) |
| test_contractions_interpreter.py:655 | test_all_valid_splits_agree_bitwise | `np.array_equal(base, got)` |
| test_data_metric.py:214 | test_through_the_metric_it_is_the_old_block_weighting_bitwise | `np.array_equal(a, b)` |
| test_fitting.py:839 | test_values_bitwise_those_of_a_derived_frame | `np.array_equal(given.objective_value, derived.objective_value)` |
| test_jet_contract.py:606 | test_no_jets_is_exactly_one_contract_call_on_the_string_as_written | `np.array_equal(got, contractions.contract(string, *arrays, **kwargs))` |
| test_optimizers_frontend.py:771 | test_frontend_is_the_backend_run_bitwise | `np.array_equal(xf.data[0], xb[0]) and np.array_equal(xf.data[1], xb[1])` |
| test_sampling_definitions.py:1801 | test_the_input_is_returned_exactly | `np.array_equal(w_i, x_i)` |
| test_sharing.py:182 | test_tied_input_is_unchanged | `np.array_equal(np.asarray(x_dense), np.asarray(y_dense))` |
| test_corewise_value_and_gradient.py:148 | test_shared_factors_slope_along_a_tied_direction | `np.testing.assert_array_equal(g[0][0], g[0][2])` |
| backend/test_uniform_padded_frame.py:428 | test_garbage_changes_nothing | `np.array_equal(mc, md)` |
| backend/test_padded_start.py:1015 | test_the_uniform_helper_ignores_garbage_in_the_old_centers | `np.array_equal(a, b)` |
| backend/test_uniform_curvature.py:1018 | test_garbage_in_the_frame_padding | `all(np.array_equal(a, b) for a, b in zip(act(lm), act(lmd)))` |
| backend/test_curvature.py:428 | test_filtered_reciprocal_reproduces_the_tied_solve_filter_bitwise | `np.array_equal(tied[ii], R[..., splits[jj]:splits[jj + 1], :])` |
| test_uniform_manifold.py:1551 | test_stack_tangents_and_garbage_padding | `np.array_equal(s._gauge_scale[0], d._gauge_scale)` |
| test_data_preparation.py:725 | test_the_method_equals_the_function_and_the_ragged_method | `np.array_equal(from_method.tucker_supercore, from_function[0])` |
| backend/test_geometry.py:407 | test_ragged | `np.array_equal(a, b)  # bitwise` (frame leaves vs reference) |
| test_weighted.py:371 | test_from_t3weights | `np.array_equal(a, b)` on weight vectors |
| test_jets.py:201 | test_no_weight_is_the_flip_alone | `np.array_equal(x, y[::-1, ::-1])` |
| test_fitting.py:1089 | _check_actions | `np.array_equal(np.asarray(qc), np.asarray(blm.curvature_quadratic(raw)))` |
| backend/test_curvature.py:2277 | test_the_tied_filter_at_no_damping_is_the_projections | `np.array_equal(a, b)` for lift factors, tied vs plain |

Other test hits (not array_equal): `bitwise` 133 lines (mostly names/comments of the tests above), `== 0.0` 40, `atol=0`/`atol=0.0` 37, `rtol=0` 4, `deterministic` 18 (e.g. `backend/test_linalg.py` pad_safe_svd), `bit for bit` 42, `tobytes` 16 (hash-key and seeded-stream comparisons, e.g. `backend/test_optimizers.py:186` `np.float64(rs).tobytes()`).

---
## Part 2 detail

### 2a. Masking helpers

| name | file:line | what it does | call sites |
|---|---|---|---|
| `ut3_apply_masks` | backend/algebra/ut3_masking.py:52 | zeroes padded regions of a UT3 (Tucker + TT supercores) by multiplying through the edge masks; "the mask chokepoint: every mask-using op masks on entry"; also asserts masks are host (`require_concrete_masks`) | 24 calls + 5 passed as a callable argument (`_select_real_slots`, `_supercore_real_slots`, `_zero_the_padding`) |
| `ufv_apply_frame_masks` | backend/algebra/ufv_masking.py:89 | same for the four frame supercores | 17 calls + 2 as argument |
| `ufv_apply_variations_masks` | backend/algebra/ufv_masking.py:146 | same for the two variation supercores | 14 calls + 8 as argument |
| `UT3.apply_masks` / `UT3Frame.apply_masks` / `UT3Variations.apply_masks` | uniform_tucker_tensor_train.py:555; uniform_frame_variations_format.py:214,737 | frontend methods wrapping the above | 4 calls |
| `_zero_the_padding` | backend/algebra/ufv_operations.py:307 | `where(keep != 0, sc, zeros_like(sc))` with the indicator obtained by applying the mask function to ones | 2 |
| `_supercore_real_slots` | backend/base/common.py:860 | host bool real-slot indicator (apply mask function to ones), used as `mask=` of corewise ops | 8 |
| `_select_real_slots` | backend/base/common.py:871 | `where(real, sc, 0)`: supercores masked, real slots bitwise unchanged | 5 |
| `_selected` (three copies) | backend/base/corewise.py:460; backend/optimization/fitting.py:514; backend/sampling/data_preparation.py:1019 | `where(mask, x, 0)`; identity if `mask is None` | 11 (all three) |
| `_masked`, `_mask_variable` | backend/sampling/sampling_variables.py:1563,1588 | mask a sampling variable by the AND of per-axis host masks | 3 and 3 |
| `_remasked_transpose_output` | backend/sampling/utv_sampling.py:101 | attach variation masks and multiply them in on a transpose output | 3 |
| `_masked_core_pair`, `_masked_directions` | backend/algebra/ut3_linalg.py:330,336 | `ut3_apply_masks` on a core pair / directions | 6 and 1 |
| `_ut3_map_real_weights`, `_ufv_map_real_weights` | backend/algebra/ut3_operations.py:271; ufv_operations.py:817 | apply `fn` on real slots; padding -> 1 before `fn`, then forced to finite 0 (double `where`) | 2 and 2 |
| `_keep_raw_padding` | uniform_manifold.py:923 | put `raw`'s padding back onto a projected tangent (`zero_padding=False`) | 2 |
| `_zero_stack_elements_that_are_not_finite` | backend/algebra/fv_operations.py:336 | zero whole stack elements whose cores are non-finite; its `finite_C` mask makes residuals nan | 2 |
| `pad_safe_svd` | backend/base/linalg.py:566 | SVD of zero-padded matrix; first q vectors bitwise zero on padded rows/columns, no rank tolerance | 9 calls (+`_tt_left_step_pad_safe`, `_ut3svd_step_pad_safe`, `_ut3svd_shared_step_pad_safe` wrappers) |
| `pad_safe_pinned_completion` | backend/base/linalg.py:1003 | orthonormal completion with every junk entry bitwise zero; masks junk of inputs at entry | 2 |
| `_real_slots` | uniform_tucker_tensor_train.py:319 | host bool real-slot indicator for packed layout (mode sizes, N) | 3 |
| option `zero_padding=` (`randn`, `randn_like`, `_filled`) | uniform_frame_variations_format.py:914,955,1007; uniform_manifold.py:978,1008,1187,1199; shared_geometry.py:268,276 | policy: default True zeroes the padding of a random draw; False keeps the raw N(0,1) draw | 14 + 8 + 7 mentions |

### 2b. Sites (all 177; also `lane_N_padding_sites.csv`)

**backend/algebra**

| file:line | function | class | kind | line |
|---|---|---|---|---|
| backend/algebra/fv_operations.py:347 | _zero_stack_elements_that_are_not_finite | F | direct | `finite_C = xnp.all(xnp.stack([xnp.all(xnp.isfinite(core), axis=tuple(range(n_stack, core.ndim)))` |
| backend/algebra/fv_operations.py:365 | _relative_residual | F | direct | `return xnp.where(xnp.isfinite(num) & xnp.isfinite(den), residual, xnp.full_like(residual, xnp.nan))` |
| backend/algebra/fv_operations.py:503 | fv_frame_consistency_residual | I | call:_zero_stack_elements_that_are_not_finite | `finite_C, families = _zero_stack_elements_that_are_not_finite(` |
| backend/algebra/fv_operations.py:506 | fv_frame_consistency_residual | F | direct | `return xnp.where(finite_C, residual, xnp.full_like(residual, xnp.nan))` |
| backend/algebra/fv_operations.py:590 | fv_centers_consistency_residual | Z | call:_zero_stack_elements_that_are_not_finite | `finite_C, families = _zero_stack_elements_that_are_not_finite(read, n_stack)` |
| backend/algebra/fv_operations.py:592 | fv_centers_consistency_residual | F | direct | `return xnp.where(finite_C, residual, xnp.full_like(residual, xnp.nan))` |
| backend/algebra/sharing.py:960 | ut3_sharing_residual | Z | call:ut3_apply_masks | `masked_tucker, _ = ut3_masking.ut3_apply_masks(data)` |
| backend/algebra/sharing.py:1025 | ufv_shared_frame_data | Z | call:ufv_apply_frame_masks | `return fv_shared_frame_data(tuple(ufv_masking.ufv_apply_frame_masks(frame_data)), groups)` |
| backend/algebra/sharing.py:1039 | ufv_share_tucker_variations | I | call:ufv_apply_variations_masks | `tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)` |
| backend/algebra/sharing.py:1044 | ufv_share_tucker_variations | Z | call:ufv_apply_variations_masks | `tied_tk, ttv = ufv_masking.ufv_apply_variations_masks((xnp.stack(list(new_tk_slices), axis=0), ttv, shape, masks))` |
| backend/algebra/sharing.py:1054 | ufv_share_tucker_variations_corewise | I | call:ufv_apply_variations_masks | `tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)` |
| backend/algebra/sharing.py:1074 | ufv_tied_variations_residual | I | call:ufv_apply_variations_masks | `tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)` |
| backend/algebra/sharing.py:1191 | ut3_tucker_weights_sharing_residual | I | direct | `masked = tucker_w_sc * tucker_mask` |
| backend/algebra/tt_orthogonalization.py:53 | _tt_left_step_pad_safe | Z | direct | `L0 = (U * out_mask[..., None, :]).reshape(lead + (rL, n, rR))    # K = rR statically (rL*n >= rR)` |
| backend/algebra/ufv_conversions.py:101 | ut3_orthogonal_representations | I | call:ut3_apply_masks | `masked_tk, masked_tt = ut3_masking.ut3_apply_masks(data)   # zero the garbage before the SVD sweep` |
| backend/algebra/ufv_operations.py:221 | ufv_variations_sum_stack | O | call:ufv_apply_variations_masks | `tkv, ttv = ufv_masking.ufv_apply_variations_masks(data)` |
| backend/algebra/ufv_operations.py:288 | ufv_frame_orthogonality_residual | I | call:ufv_apply_frame_masks | `mdown, mup, mleft, mright = ufv_masking.ufv_apply_frame_masks(data)   # zero the padding (mask-once)` |
| backend/algebra/ufv_operations.py:295 | dev | O | direct | `return xnp.max(xnp.abs(G - xnp.eye(n) * mask[..., None, :]), axis=(0, -2, -1))` |
| backend/algebra/ufv_operations.py:315 | _zero_the_padding | I | call:apply_masks | `real = apply_masks(tuple(xnp.ones_like(sc) for sc in supercores) + tuple(statics))` |
| backend/algebra/ufv_operations.py:316 | _zero_the_padding | Z | direct | `return tuple(xnp.where(keep != 0, sc, xnp.zeros_like(sc)) for sc, keep in zip(supercores, real))` |
| backend/algebra/ufv_operations.py:334 | _masked_frame_as_ragged | I | call:_zero_the_padding | `masked = _zero_the_padding(ufv_masking.ufv_apply_frame_masks, data[:4], data[4:])` |
| backend/algebra/ufv_operations.py:429 | ufv_centers_consistency_residual | O | call:_zero_the_padding | `masked_Vc_sc, masked_Hc_sc = _zero_the_padding(` |
| backend/algebra/ufv_operations.py:503 | _real_rcond | O | direct | `return (float(np.finfo(dtype).eps) * real)[..., None]` |
| backend/algebra/ufv_operations.py:589 | ufv_lift_factors | I | call:ufv_apply_frame_masks | `down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame_data)   # guards: host masks` |
| backend/algebra/ufv_operations.py:607 | ufv_lift_factors | Z | direct | `tucker_pinvs = tucker_pinvs * (down_mask[..., :, None] & up_mask[..., None, :])   # (d,)+C+(nD, nU)` |
| backend/algebra/ufv_operations.py:608 | ufv_lift_factors | Z | direct | `tucker_svals = tucker_svals * _real_values(up_mask, down_mask, tucker_svals.shape[-1])` |
| backend/algebra/ufv_operations.py:621 | ufv_lift_factors | Z | direct | `bond_svals = bond_svals * _real_values(rows, cols, bond_svals.shape[-1])` |
| backend/algebra/ufv_operations.py:715 | ufv_tied_lift_factors | Z | direct | `tied_filters.append(sharing_module._tied_filter(shared_data, gi, lift_factors.eps, eff_rcond) * real)` |
| backend/algebra/ufv_operations.py:830 | go | I | direct | `neutral = xnp.where(m, w, 1.0)              # padding (canonical 0 OR garbage) -> 1: fn safe, grad finite` |
| backend/algebra/ufv_operations.py:831 | go | Z | direct | `return xnp.where(m, fn(xnp, neutral), 0.0)  # real slots: fn(w). padding: the canonical finite 0` |
| backend/algebra/ufv_operations.py:841 | ufv_reciprocal_weights | Z | call:_ufv_map_real_weights | `return _ufv_map_real_weights(weights, lambda xnp, w: 1.0 / w)` |
| backend/algebra/ufv_operations.py:847 | ufv_sqrt_weights | Z | call:_ufv_map_real_weights | `return _ufv_map_real_weights(weights, lambda xnp, w: xnp.sqrt(w))` |
| backend/algebra/uniform_padded_frames.py:213 | ufv_padded_frame | O | call:ufv_apply_frame_masks | `D0, U0, L0, R0 = ufv_masking.ufv_apply_frame_masks(old_frame_data)              # masked once` |
| backend/algebra/uniform_padded_frames.py:549 | _utv_align_kernel | O | call:ufv_apply_frame_masks | `D, U, L, R = ufv_masking.ufv_apply_frame_masks((D, U, L, R, shape, masks))            # masked once` |
| backend/algebra/uniform_padded_frames.py:550 | _utv_align_kernel | O | call:ufv_apply_variations_masks | `V, H = ufv_masking.ufv_apply_variations_masks((V, H, shape, ufv_masking.ufv_variation_masks(masks)))` |
| backend/algebra/uniform_padded_frames.py:747 | ufv_compact_frame | Z | call:ufv_apply_frame_masks | `return ufv_masking.ufv_apply_frame_masks((D, U, L, R, shape, masks)) + (tuple(shape), masks)` |
| backend/algebra/ut3_constructors.py:106 | _ut3_constant | Z | call:ut3_apply_masks | `masked_tucker, masked_tt = ut3_masking.ut3_apply_masks((tucker_supercore, tt_supercore, shape, masks))` |
| backend/algebra/ut3_conversions.py:120 | ut3_to_dense | I | call:ut3_apply_masks | `masked_tucker, masked_tt = ut3_masking.ut3_apply_masks(x)` |
| backend/algebra/ut3_linalg.py:146 | ut3_inner_product | I | call:ut3_apply_masks | `mtk_x, mtt_x = ut3_masking.ut3_apply_masks(x)` |
| backend/algebra/ut3_linalg.py:147 | ut3_inner_product | I | call:ut3_apply_masks | `mtk_y, mtt_y = ut3_masking.ut3_apply_masks(y)` |
| backend/algebra/ut3_linalg.py:171 | ut3_norm_orthogonalized | I | call:ut3_apply_masks | `_, mtt = ut3_masking.ut3_apply_masks(x)` |
| backend/algebra/ut3_linalg.py:333 | _masked_core_pair | Z | call:ut3_apply_masks | `return tuple(ut3_masking.ut3_apply_masks(data))` |
| backend/algebra/ut3_linalg.py:340 | _masked_directions | Z | call:ut3_apply_masks | `return tuple(ut3_masking.ut3_apply_masks((core_directions[0], core_directions[1], theta[2], theta[3])))` |
| backend/algebra/ut3_linalg.py:356 | ut3_inner_product_corewise_transpose | I | call:_masked_core_pair | `grad_tk, grad_tt = t3_linalg.t3_inner_product_corewise_transpose(_masked_core_pair(z), _masked_core_pair(theta))` |
| backend/algebra/ut3_linalg.py:358 | ut3_inner_product_corewise_transpose | Z | call:ut3_apply_masks | `return tuple(ut3_masking.ut3_apply_masks((grads[0], grads[1], theta[2], theta[3])))` |
| backend/algebra/ut3_linalg.py:369 | ut3_precompute_inner_product_sweep | Z | call:_masked_core_pair | `return t3_linalg.t3_precompute_inner_product_sweep(_masked_core_pair(z), _masked_core_pair(theta))` |
| backend/algebra/ut3_linalg.py:422 | ut3_inner_product_corewise_hessian_from_sweep | I | call:_masked_core_pair | `_masked_core_pair(z), _masked_core_pair(theta), _masked_directions(core_directions, theta), sweep)` |
| backend/algebra/ut3_linalg.py:422 | ut3_inner_product_corewise_hessian_from_sweep | I | call:_masked_directions | `_masked_core_pair(z), _masked_core_pair(theta), _masked_directions(core_directions, theta), sweep)` |
| backend/algebra/ut3_linalg.py:423 | ut3_inner_product_corewise_hessian_from_sweep | Z | call:ut3_apply_masks | `return tuple(ut3_masking.ut3_apply_masks((grads[0], grads[1], theta[2], theta[3])))` |
| backend/algebra/ut3_operations.py:84 | ut3_squash_tails | Z | call:ut3_apply_masks | `tk, tt = ut3_masking.ut3_apply_masks(data)` |
| backend/algebra/ut3_operations.py:291 | go | I | direct | `neutral = xnp.where(m, w, 1.0)         # padding (canonical 0 OR garbage) -> 1: fn safe, grad finite` |
| backend/algebra/ut3_operations.py:292 | go | Z | direct | `return xnp.where(m, fn(xnp, neutral), 0.0)   # real slots: fn(w). padding: the canonical finite 0` |
| backend/algebra/ut3_operations.py:314 | ut3_reciprocal_weights | Z | call:_ut3_map_real_weights | `return _ut3_map_real_weights(weights, lambda xnp, w: 1.0 / w)` |
| backend/algebra/ut3_operations.py:323 | ut3_sqrt_weights | Z | call:_ut3_map_real_weights | `return _ut3_map_real_weights(weights, lambda xnp, w: xnp.sqrt(w))` |
| backend/algebra/ut3_orthogonalization.py:51 | ut3_orthogonality_residual | I | call:ut3_apply_masks | `tucker_sc, tt_sc = ut3_masking.ut3_apply_masks(data)  # guards: masks must be host (not traced)` |
| backend/algebra/ut3_orthogonalization.py:56 | ut3_orthogonality_residual | O | direct | `resid = xnp.max(xnp.abs(Mt - xnp.eye(n) * tucker_mask[..., None, :]), axis=(0, -2, -1))  # -> stack_shape` |
| backend/algebra/ut3_orthogonalization.py:150 | down_orthogonalize_tucker_supercores | Z | direct | `U_o_x = U_o_x * out_mask[..., None, :]` |
| backend/algebra/ut3_orthogonalization.py:163 | ut3_down_orthogonalize_tucker_cores | I | call:ut3_apply_masks | `mtk, mtt = ut3_masking.ut3_apply_masks(data)` |
| backend/algebra/ut3_orthogonalization.py:206 | up_orthogonalize_tt_supercores | Z | direct | `U_ab_x = U_ab_x * out_mask[..., None, :]` |
| backend/algebra/ut3_orthogonalization.py:217 | ut3_up_orthogonalize_tt_cores | I | call:ut3_apply_masks | `mtk, mtt = ut3_masking.ut3_apply_masks(data)` |
| backend/algebra/ut3_orthogonalization.py:240 | ut3_left_orthogonalize_tt_cores | I | call:ut3_apply_masks | `mtk, mtt = ut3_masking.ut3_apply_masks(data)    # the Tucker supercore is returned masked` |
| backend/algebra/ut3_orthogonalization.py:253 | ut3_right_orthogonalize_tt_cores | I | call:ut3_apply_masks | `mtk, mtt = ut3_masking.ut3_apply_masks(data)    # the Tucker supercore is returned masked` |
| backend/algebra/ut3_svd.py:77 | ut3svd | I | call:ut3_apply_masks | `masked_tucker, masked_tt = ut3_masking.ut3_apply_masks(data)   # guards: masks must be host` |
| backend/algebra/ut3_svd.py:124 | ut3svd | Z | direct | `ss_tucker = ss_tucker * new_masks[0]` |
| backend/algebra/ut3_svd.py:125 | ut3svd | Z | direct | `ss_tt = ss_tt * new_masks[1]` |
| backend/algebra/ut3_svd.py:165 | _reduce_left_to_right | I | call:ut3_apply_masks | `masked_tucker, masked_tt = ut3_masking.ut3_apply_masks(data)   # guards: masks must be host` |
| backend/algebra/ut3_svd.py:220 | _ut3svd_step | Z | direct | `U = U * frame_mask.reshape(stack_shape + (1, -1))` |
| backend/algebra/ut3_svd.py:221 | _ut3svd_step | Z | direct | `ss_frame = ss_frame * frame_mask` |
| backend/algebra/ut3_svd.py:222 | _ut3svd_step | Z | direct | `Vt = Vt * frame_mask.reshape(stack_shape + (-1, 1))` |
| backend/algebra/ut3_svd.py:229 | _ut3svd_step | Z | direct | `U = U * tt_mask_i.reshape(stack_shape + (1, -1))` |
| backend/algebra/ut3_svd.py:230 | _ut3svd_step | Z | direct | `ss_tt = ss_tt * tt_mask_i` |
| backend/algebra/ut3_svd.py:231 | _ut3svd_step | Z | direct | `Vt = Vt * tt_mask_i.reshape(stack_shape + (-1, 1))` |
| backend/algebra/ut3_svd.py:266 | _ut3svd_step_pad_safe | Z | direct | `U = U * frame_mask.reshape(stack_shape + (1, -1))` |
| backend/algebra/ut3_svd.py:267 | _ut3svd_step_pad_safe | Z | direct | `ss_frame = ss_frame * frame_mask` |
| backend/algebra/ut3_svd.py:268 | _ut3svd_step_pad_safe | Z | direct | `Vt = Vt * frame_mask.reshape(stack_shape + (-1, 1))` |
| backend/algebra/ut3_svd.py:275 | _ut3svd_step_pad_safe | Z | direct | `U = U * tt_mask_i.reshape(stack_shape + (1, -1))` |
| backend/algebra/ut3_svd.py:276 | _ut3svd_step_pad_safe | Z | direct | `ss_tt = ss_tt * tt_mask_i` |
| backend/algebra/ut3_svd.py:277 | _ut3svd_step_pad_safe | Z | direct | `Vt = Vt * tt_mask_i.reshape(stack_shape + (-1, 1))` |
| backend/algebra/ut3_svd.py:400 | ut3svd_supercores | Z | direct | `ss_tt0 = ss_tt0 * tt_masks[0]` |
| backend/algebra/ut3_svd.py:440 | _ut3svd_shared_step | Z | direct | `U = U * tt_mask_i.reshape(stack_shape + (1, -1))` |
| backend/algebra/ut3_svd.py:441 | _ut3svd_shared_step | Z | direct | `ss = ss * tt_mask_i` |
| backend/algebra/ut3_svd.py:442 | _ut3svd_shared_step | Z | direct | `Vt = Vt * tt_mask_i.reshape(stack_shape + (-1, 1))` |
| backend/algebra/ut3_svd.py:469 | _ut3svd_shared_step_pad_safe | Z | direct | `U = U * tt_mask_i.reshape(stack_shape + (1, -1))` |
| backend/algebra/ut3_svd.py:470 | _ut3svd_shared_step_pad_safe | Z | direct | `ss = ss * tt_mask_i` |
| backend/algebra/ut3_svd.py:471 | _ut3svd_shared_step_pad_safe | Z | direct | `Vt = Vt * tt_mask_i.reshape(stack_shape + (-1, 1))` |
| backend/algebra/ut3_svd.py:596 | _ut3svd_shared_supercores | Z | direct | `ss_tt0 = ss_tt0 * tt_masks[0]` |
| backend/algebra/ut3_svd.py:642 | _ut3svd_shared_supercores | Z | direct | `Y = Y * group_mask.reshape(stack_shape + (1, -1))` |
| backend/algebra/ut3_svd.py:643 | _ut3svd_shared_supercores | Z | direct | `ss = ss * group_mask` |
| backend/algebra/ut3_svd.py:664 | _ut3svd_shared_supercores | Z | direct | `ss_last = ss_last0 * tt_masks[-1]` |
| backend/algebra/utv_operations.py:328 | utv_to_ut3 | Z | call:_select_real_slots | `tucker_supercore, tt_supercore = _select_real_slots(` |
| backend/algebra/utv_operations.py:415 | utv_corewise_retract | Z | call:_select_real_slots | `new_tk, new_tt = _select_real_slots(   # a new point, masked` |
| backend/algebra/utv_operations.py:440 | masked | I | call:_supercore_real_slots | `real = _supercore_real_slots(ufv_masking.ufv_apply_variations_masks, v[:2], v[2:])` |
| backend/algebra/utv_operations.py:441 | masked | Z | direct | `return tuple(xnp.where(m, sc, xnp.zeros((), dtype=sc.dtype)) for sc, m in zip(v[:2], real))` |
| backend/algebra/utv_operations.py:467 | utv_orthogonal_gauge_projection | I | call:ufv_apply_frame_masks | `down_sc, _up, left_sc, _right = ufv_masking.ufv_apply_frame_masks(frame_data)` |
| backend/algebra/utv_operations.py:468 | utv_orthogonal_gauge_projection | I | call:ufv_apply_variations_masks | `tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)` |
| backend/algebra/utv_operations.py:514 | utv_oblique_gauge_projection | I | call:ufv_apply_frame_masks | `down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame_data)` |
| backend/algebra/utv_operations.py:515 | utv_oblique_gauge_projection | I | call:ufv_apply_variations_masks | `tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)` |
| backend/algebra/utv_operations.py:559 | utv_gauge_residual | I | call:ufv_apply_frame_masks | `down_sc, _up, left_sc, _right = ufv_masking.ufv_apply_frame_masks(frame_data)` |
| backend/algebra/utv_operations.py:560 | utv_gauge_residual | I | call:ufv_apply_variations_masks | `tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)` |
| backend/algebra/utv_operations.py:597 | utv_project_ut3_onto_tangent_space | I | call:ufv_apply_frame_masks | `down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame_data)` |
| backend/algebra/utv_operations.py:598 | utv_project_ut3_onto_tangent_space | I | call:ut3_apply_masks | `other_tk, other_tt = ut3_masking.ut3_apply_masks(x_data)` |
| backend/algebra/utv_operations.py:722 | utv_corewise_lift | I | call:ufv_apply_variations_masks | `tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)            # mask on entry (own masks)` |
| backend/algebra/utv_operations.py:731 | utv_corewise_lift | Z | call:ut3_apply_masks | `return tuple(ut3_masking.ut3_apply_masks((Bdot, Gdot, shape, masks))) + (shape, masks)` |
| backend/algebra/utv_operations.py:748 | utv_corewise_lift_transpose | I | call:ut3_apply_masks | `Bd, Gd = ut3_masking.ut3_apply_masks(core_variations)                          # mask on entry (own masks)` |
| backend/algebra/utv_operations.py:757 | utv_corewise_lift_transpose | Z | call:ufv_apply_variations_masks | `return tuple(ufv_masking.ufv_apply_variations_masks((V, H, shape, masks))) + (shape, masks)` |

**backend/base**

| file:line | function | class | kind | line |
|---|---|---|---|---|
| backend/base/common.py:856 | require_pads_cover | C | direct | `raise ValueError('padded size %s=%d is too small: this object needs %s >= %d.%s'` |
| backend/base/common.py:867 | _supercore_real_slots | I | call:apply_masks | `real = apply_masks(tuple(np.ones(np.shape(sc)) for sc in supercores) + tuple(statics))` |
| backend/base/common.py:879 | _select_real_slots | I | call:_supercore_real_slots | `real = _supercore_real_slots(apply_masks, supercores, statics)` |
| backend/base/common.py:880 | _select_real_slots | Z | direct | `return tuple(xnp.where(m, sc, xnp.zeros((), dtype=sc.dtype)) for sc, m in zip(supercores, real))` |
| backend/base/corewise.py:223 | corewise_dot | M | direct | `return xnp.sum(_selected(X, mask) * _selected(Y, mask))` |
| backend/base/corewise.py:266 | corewise_stack_dot | M | direct | `return xnp.sum(_selected(X, mask) * _selected(Y, mask), axis=tuple(range(n_stack, xnp.ndim(X))))` |
| backend/base/corewise.py:443 | corewise_equal | Z | call:_selected | `return x.shape == y.shape and bool(np.array_equal(_selected(x, mask), _selected(y, mask)))` |
| backend/base/corewise.py:471 | _selected | S | direct | `return xnp.where(np.asarray(mask, dtype=bool), x, xnp.zeros((), dtype=xnp.result_type(x)))` |
| backend/base/linalg.py:687 | pad_safe_svd | S | direct | `key_n = xnp.where(row_mask, 0, N) + xnp.arange(N)               # distinct ints: real rows first,` |
| backend/base/linalg.py:693 | pad_safe_svd | M | direct | `t_x = xnp.max(xnp.abs(Q_nx) * (~row_mask)[..., :, None], axis=-2) > 0.5` |
| backend/base/linalg.py:708 | pad_safe_svd | Z | direct | `W1_xk = xnp.where(t_x[..., :, None] & ~pino_k[..., None, :], 0.0, W1_xk)   # exact-arithmetic-zero dirt` |
| backend/base/linalg.py:711 | pad_safe_svd | Z | direct | `ss_k = xnp.where(pino_k, 0.0, So_k)                             # zero pins BY FLAG (n < m support),` |
| backend/base/linalg.py:712 | pad_safe_svd | Z | direct | `ss_k = xnp.where(xnp.arange(M) < q[..., None], ss_k, 0.0)       #   then the sigma ~= 0 tail exactly` |
| backend/base/linalg.py:716 | pad_safe_svd | S | direct | `key_m = xnp.where(col_mask, 0, M) + xnp.arange(M)` |
| backend/base/linalg.py:1077 | pad_safe_pinned_completion | I | direct | `A_nx = xnp.concatenate([xnp.where(rm[..., :, None] & pm[..., None, :], xnp.broadcast_to(pinned, lead + (n, s)), 0.0),` |
| backend/base/linalg.py:1078 | pad_safe_pinned_completion | I | direct | `xnp.where(rm[..., :, None] & sm[..., None, :], xnp.broadcast_to(seeds, lead + (n, m)), 0.0)],` |

**backend/optimization**

| file:line | function | class | kind | line |
|---|---|---|---|---|
| backend/optimization/fitting.py:488 | _y_metric_y_terms | O | call:_selected | `y = _selected(y, mode_sizes, xnp)                                   # then mask` |
| backend/optimization/fitting.py:489 | _y_metric_y_terms | O | call:_selected | `full = None if full is None else _selected(full, mode_sizes, xnp)` |
| backend/optimization/fitting.py:523 | _selected | S | direct | `return xnp.where(mask, x, xnp.zeros((), x.dtype))` |
| backend/optimization/geometry.py:715 | _uniform_lift_sigma_min | S | direct | `s_min = xnp.min(xnp.min(xnp.where(real, s, xnp.inf), axis=-1), axis=0)             # over values, slots` |
| backend/optimization/geometry.py:739 | _uniform_manifold_curvature_data | I | call:ut3_apply_masks | `z = tuple(ut3_masking.ut3_apply_masks(z)) + (z[2], z[3])` |
| backend/optimization/geometry.py:767 | _ufv_padded_centers | Z | call:ufv_apply_variations_masks | `V, H = ufv_masking.ufv_apply_variations_masks(old_variations)` |
| backend/optimization/geometry.py:1126 | _uniform_additive_retraction | I | call:_supercore_real_slots | `real = _supercore_real_slots(ut3_masking.ut3_apply_masks, point_sc, statics)` |
| backend/optimization/geometry.py:1127 | _uniform_additive_retraction | Z | direct | `return tuple(xnp.where(lift(m), lift(P) + dP, xnp.zeros((), dtype=dP.dtype))` |
| backend/optimization/geometry.py:1211 | project | Z | call:_select_real_slots | `return _select_real_slots(ufv_masking.ufv_apply_variations_masks, var_sc[:2], self._variations(var_sc)[2:])` |

**backend/sampling**

| file:line | function | class | kind | line |
|---|---|---|---|---|
| backend/sampling/data_preparation.py:1010 | ut3_unscale_coordinates | O | call:_selected | `scales_dN = _selected(scales, mode_mask_dN)                                         # masked, then cast` |
| backend/sampling/data_preparation.py:1011 | ut3_unscale_coordinates | Z | call:_selected | `tucker_supercore = _selected(tucker_supercore, down[..., None] & mode_mask)` |
| backend/sampling/data_preparation.py:1012 | ut3_unscale_coordinates | Z | call:_selected | `tt_supercore = _selected(tt_supercore, left[:-1, ..., None, None] & down[..., None, :, None]` |
| backend/sampling/data_preparation.py:1026 | _selected | S | direct | `return xnp.where(mask, x, xnp.zeros((), dtype=x.dtype))` |
| backend/sampling/jets.py:495 | _probe_pairs | C | direct | `raise TypeError('%s: the full weight is in the form of %s, one packed array; got a PackedVectors (its '` |
| backend/sampling/packing.py:297 | pack_vectors | C | direct | `raise ValueError('pack_vectors: N = %d is below the width of vectors[%d], %d (N >= max(N_i): padding never '` |
| backend/sampling/sampling_variables.py:1585 | _masked | I | direct | `return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))` |
| backend/sampling/sampling_variables.py:1597 | _mask_variable | Z | call:_masked | `return _masked(value, _UNIFORM_MASKS['w'], setting.masks)` |
| backend/sampling/sampling_variables.py:1601 | _mask_variable | Z | call:_mask_variable | `return tuple(_mask_variable(block, part, setting) for block, part in zip(blocks, value))` |
| backend/sampling/sampling_variables.py:1607 | _mask_variable | Z | call:_masked | `return _masked(value, _SIZE_MASKS[size], setting.masks)` |
| backend/sampling/sampling_variables.py:2307 | sampling_variables | O | call:_masked | `inputs[name] = _masked(inputs[name], _UNIFORM_MASKS[name], masks)    # entry in _UNIFORM_MASKS)` |
| backend/sampling/sampling_variables.py:2309 | sampling_variables | O | call:_mask_variable | `held_values[name] = _mask_variable(name, held_values[name], setting)` |
| backend/sampling/sampling_variables.py:2331 | sampling_variables | Z | call:_mask_variable | `out = tuple(_mask_variable(name, value, setting) for name, value in zip(want, out))` |
| backend/sampling/utv_sampling.py:110 | _remasked_transpose_output | I | call:ufv_apply_variations_masks | `V_tilde, H_tilde = ufv_masking.ufv_apply_variations_masks((V_tilde, H_tilde, frame_data[4], masks))` |
| backend/sampling/utv_sampling.py:131 | utv_probe_transpose | Z | call:_remasked_transpose_output | `return _remasked_transpose_output(frame, V_tilde, H_tilde)` |
| backend/sampling/utv_sampling.py:151 | utv_apply_transpose | Z | call:_remasked_transpose_output | `return _remasked_transpose_output(frame, V_tilde, H_tilde)` |
| backend/sampling/utv_sampling.py:170 | utv_entries_transpose | Z | call:_remasked_transpose_output | `return _remasked_transpose_output(frame, V_tilde, H_tilde)` |

**frontend**

| file:line | function | class | kind | line |
|---|---|---|---|---|
| fitting.py:460 | data_metric | Z | direct | `m = xnp.where(ut3._real_slots(sizes, N, m.ndim), m, xnp.zeros((), dtype=m.dtype))   # masked` |
| fitting.py:701 | _require_at_frame | I | call:ufv_apply_frame_masks | `a, b = ufv_masking.ufv_apply_frame_masks(frame.data), ufv_masking.ufv_apply_frame_masks(p.frame.data)` |
| fitting.py:1094 | prepare_batch | C | direct | `raise ValueError('%s: %s is packed to N = %d, where the point is padded to N = %d; pack its ragged '` |
| optimizers.py:307 | _old_point_data | C | direct | `raise ValueError('newton_cg: padded_from is padded to N=%d, x0 to N=%d; repack it with '` |
| shared_geometry.py:274 | randn | Z | call:_keep_raw_padding | `return um._keep_raw_padding(self.project(raw), raw)` |
| uniform_frame_variations_format.py:217 | apply_masks | I | call:ufv_apply_frame_masks | `down_sc, up_sc, left_sc, right_sc = masking.ufv_apply_frame_masks(self.data)` |
| uniform_frame_variations_format.py:377 | corewise_equal | Z | call:_supercore_real_slots | `and cw.corewise_equal(self.data[:4], other.data[:4], mask=common._supercore_real_slots(` |
| uniform_frame_variations_format.py:384 | to_t3frame | I | call:apply_masks | `result = ufv_conversions.ut3frame_to_t3frame(self.apply_masks().data)` |
| uniform_frame_variations_format.py:716 | allclose | O | call:_supercore_real_slots | `real = common._supercore_real_slots(masking.ufv_apply_variations_masks, self.supercores,` |
| uniform_frame_variations_format.py:734 | corewise_equal | Z | call:_supercore_real_slots | `and cw.corewise_equal(self.supercores, other.supercores, mask=common._supercore_real_slots(` |
| uniform_frame_variations_format.py:739 | apply_masks | I | call:ufv_apply_variations_masks | `masked_tk_supercore, masked_tt_supercore = masking.ufv_apply_variations_masks(self.data)` |
| uniform_frame_variations_format.py:767 | to_t3variations | I | call:apply_masks | `result = ufv_conversions.ut3variations_to_t3variations(self.apply_masks().data)` |
| uniform_frame_variations_format.py:931 | _filled | Z | call:_select_real_slots | `tkv, ttv = common._select_real_slots(masking.ufv_apply_variations_masks, (tkv, ttv),` |
| uniform_frame_variations_format.py:1697 | ufv_aligned_padded_frame | C | direct | `raise ValueError('ufv_aligned_padded_frame: the hint is padded to N=%d, x_old to N=%d; repack it with '` |
| uniform_manifold.py:264 | _check_same_tangent_space | I | call:ufv_apply_frame_masks | `or safety.frames_equal_or_skip(ufv_masking.ufv_apply_frame_masks(self.frame.data),` |
| uniform_manifold.py:265 | _check_same_tangent_space | I | call:ufv_apply_frame_masks | `ufv_masking.ufv_apply_frame_masks(other.frame.data))):` |
| uniform_manifold.py:826 | stack_tangents | I | call:ufv_apply_frame_masks | `ufv_masking.ufv_apply_frame_masks(t.frame.data), ufv_masking.ufv_apply_frame_masks(frame.data))):` |
| uniform_manifold.py:930 | _keep_raw_padding | I | call:_supercore_real_slots | `real = common._supercore_real_slots(ufv_masking.ufv_apply_variations_masks, pd[:2], pd[2:])` |
| uniform_manifold.py:931 | _keep_raw_padding | S | direct | `selected = tuple(xnp.where(m, p, r) for m, p, r in zip(real, pd[:2], rd[:2]))` |
| uniform_manifold.py:989 | randn | Z | call:_keep_raw_padding | `return self.project(raw) if zero_padding else _keep_raw_padding(self.project(raw), raw)` |
| uniform_manifold.py:1213 | project | I | call:_select_real_slots | `selected = common._select_real_slots(ufv_masking.ufv_apply_variations_masks, vd[:2], vd[2:])` |
| uniform_tucker_tensor_train.py:285 | allclose | O | call:_real_slots | `real = _real_slots(self.mode_sizes, width, len(mine))    # HOST bool: the real slots` |
| uniform_tucker_tensor_train.py:286 | allclose | I | direct | `a = xnp.where(real, self.array[..., :width], xnp.zeros((), dtype=self.array.dtype))` |
| uniform_tucker_tensor_train.py:287 | allclose | I | direct | `b = xnp.where(real, other.array[..., :width], xnp.zeros((), dtype=other.array.dtype))` |
| uniform_tucker_tensor_train.py:303 | corewise_equal | Z | call:_real_slots | `mask=_real_slots(self.mode_sizes, self.N, np.ndim(self.array))))` |
| uniform_tucker_tensor_train.py:359 | _require_packed | C | direct | `raise ValueError('%s: %s is packed to N = %d, where %s is padded to N = %d; repack it with '` |
| uniform_tucker_tensor_train.py:557 | apply_masks | I | call:ut3_apply_masks | `mtk, mtt = ut3_masking.ut3_apply_masks(self.data)` |
| uniform_tucker_tensor_train.py:708 | corewise_equal | Z | call:_supercore_real_slots | `and cw.corewise_equal(self.supercores, other.supercores, mask=common._supercore_real_slots(` |
| uniform_tucker_tensor_train.py:724 | __add__ | C | direct | `raise ValueError('Cannot add UniformTuckerTensorTrains with different padded mode widths N: %d vs %d '` |
| uniform_tucker_tensor_train.py:748 | inner | C | direct | `raise ValueError('Cannot inner-product UniformTuckerTensorTrains with different padded mode widths N: '` |

### 2c. Docstring / doc sentences that promise something about returned padding, or require something of input padding

Return promises (padding of what a function returns):

| file:line | sentence (trimmed) |
|---|---|
| backend/base/linalg.py:589-590,645 | `pad_safe_svd`: `U[..., :q]` bitwise zero on padded rows, `Vt[..., :q, :]` bitwise zero on padded columns (exact `== 0.0`, not small); "returns clean factors" |
| backend/base/linalg.py:1014,1032 | `pad_safe_pinned_completion`: every junk entry of the result bitwise zero |
| backend/algebra/ut3_masking.py:66; ufv_masking.py:109,162 | apply_masks: "Zero the padded (garbage) regions" |
| backend/algebra/ufv_operations.py:451 | "The output masks are the template's; the padding is zero." |
| backend/algebra/ufv_operations.py:548,551,561 | padded singular values exactly zero ("re-masked ... so their padding is exactly zero whatever the SVD's ...") |
| backend/algebra/ufv_operations.py:821,837,845; ut3_operations.py:275,301,320; uniform_frame_variations_format.py:1339,1345; uniform_tucker_tensor_train.py:1660,1666 | weights `reciprocal`/`sqrt`/map: "the padding stays a canonical, finite 0" |
| backend/algebra/ut3_linalg.py:386-392 | corewise Hessian output "re-masked with theta's masks (exactly-zero padding)" |
| backend/algebra/utv_operations.py:686 | `utv_...` "re-masked with them, so its padding is exactly zero" |
| backend/algebra/ut3_orthogonalization.py:140-141 | `out_mask` ... "keeping the result in canonical clean-padding form" |
| backend/algebra/tt_orthogonalization.py:44-45,76 | output chain bitwise-clean |
| backend/algebra/uniform_padded_frames.py:123,313,723; ufv_compact_frame | completion "junk bitwise zero"; "junk rows and unselected columns exactly zero"; compact frame "junk-last, junk zeroed" |
| backend/algebra/ut3_operations.py:350 | "each output slot comes from exactly one input slot (garbage padding stays in the padding)" |
| backend/algebra/ut3_operations.py:208-211 | absorb: "Garbage padding in gives garbage padding out, which the equivalence contract declares don't-care" (a non-promise) |
| backend/algebra/sharing.py:400-402,1037 | tie ops: "Garbage-transparent"; "re-mask makes the output masked-clean (real blocks untouched)" |
| backend/sampling/utv_sampling.py:20,108 | transpose output re-masked; real block unchanged bit for bit |
| backend/sampling/packing.py:47,233 | packing: "every slot of the padding exactly zero" |
| backend/sampling/ut3_sampling.py:255-259 | "whatever the padding holds" (input), real block equals ragged |
| uniform_frame_variations_format.py:957,1010; uniform_manifold.py:985,1190; shared_geometry.py:270 | `randn`: padding zero (through `project`), or the raw draw with `zero_padding=False` |
| uniform_tucker_tensor_train.py:556 | `apply_masks`: "Zero the padded regions (the masks are unchanged)" |
| docs/release_notes.md:196 | "Uniform transposes return exact zeros in their padding. Results that respect padding is don't-care ..." |
| docs/howdoi/weights.md:454,579,593 | "The padding holds zeros"; "padding stays zero" after `ut3_reciprocal_weights` |
| docs/howdoi/orthogonalize.md:390 | TT supercore "and its padding is zero" |
| docs/howdoi/safety.md:580 | "returns the four supercores with the padding zeroed" |
| docs/glossary.md:119,703-704 | pad-safe SVD: bitwise zero on padding; mask-once: "re-mask after a step that writes into padding" |
| docs/contributor/verification_records.md:158 | "junk bitwise zero" (padded start) |
| docs/contributor/uniform_internals.md:16-17 | mask on entry; mask again after a step that writes into the padding (SVD) |
| docs/contributor/uniform_polymorphism.md:59-61 | "Where a step writes junk back into the padding (an SVD, chiefly), the output is masked again" |

Requirements on input padding beyond being finite (or the convention that padding is a canonical zero or must be masked):

| file:line | sentence (trimmed) |
|---|---|
| backend/algebra/ut3_svd.py:345-346 | `ut3svd_supercores` (raw primitive): "**zero padding in** -- both supercores must be masked; nonzero padding changes the result" |
| backend/base/linalg.py:567 | `pad_safe_svd` input A: "padded rows/columns identically zero" (signature comment); `pad_safe_pinned_completion` pinned/seeds: "junk entries anything (masked at entry)" (no requirement) |
| backend/sampling/jets.py:496 | "`.array` is the packed array, whose padding must be finite: this function holds no masks" |
| backend/algebra/ut3_operations.py:218,249; ufv_operations.py:765; uniform_tucker_tensor_train.py:1625; docs/contributor/weighted_internals.md:159 | weights: "a weight whose mask calls slot i padding carries a canonical zero there, so absorbing it zeroes a real slot" (weights masks must match the object's) |
| backend/algebra/ut3_operations.py:283-290 | weights padding must end finite: "masking downstream works by multiplication" (`0 * inf = nan`) |
| backend/algebra/utv_operations.py:774 | "Weighting does not mask; the reduction does ... Precondition: the weight's masks (broadcast over K)" match |
| backend/algebra/ufv_operations.py:405-407; utv_operations.py:429-430,460 | mask-once on entry, with the frame's own masks; garbage in the padding zeroed |
| backend/sampling/sampling_variables.py:2121,2131 | sample `w`: "its padding anything" |
| docs/uniform_equivalence_contract.md:118-119 | "**The fill must be finite.** ... `0 x NaN = NaN`, so padding filled with NaN/inf can poison masked ..." (finite is the only requirement) |
| docs/uniform_equivalence_contract.md:21-25,135 | real parts only meaningful; "anything in the padding is free"; "The contract says nothing about the garbage" |
| docs/uniform_equivalence_contract.md:113-116 | mode/shape padding is a prefix (real data in [0:Ni], zeros in [Ni:N]) for packed arrays: "correct because the padding is inert zeros" |
| docs/howdoi/weights.md:565-579 | "Keep the padding" of weights consistent: zero in padding; `random_weights` positive on real, zero in padding |
| docs/howdoi/checking.md:742 | `frames_equal` "compares them padding included (the full frame data raises)" |
| docs/uniform_masks_vs_ranks.md:97 | different masks but equal padded shape would silently add to a wrong result |
| docs/contributor/sharing_internals.md:162 | uniform companion masks the frame's supercores first (garbage tolerated) |
| uniform_tucker_tensor_train.py:297-298,703-704 | `corewise_equal` does not compare padding ("`nan` there leaves an object corewise-equal to itself") |

### 2d. Tests concerning padding contents (100; also `p2_tests.csv`)

Selection: a name or at least three body mentions of garbage/junk/poison/dirty/padding/inert, or nan/inf plus a padding word. "Asserts" is a heuristic tag from the body (garbage-in = a run with junk in the padding is compared with a clean run; zero-check = output padding compared to zero or `~mask`; nan/inf = nonfinite values present) plus the test's docstring first line if any; for the rest the test name is the best one-line statement.

| file:line | test | mentions | asserts (heuristic) | docstring |
|---|---|---|---|---|
| backend/test_frame_consistency.py:562 | test_garbage_in_the_padding_changes_nothing | 10 | garbage-in | The frame is masked with its own masks and the centers with its variation masks, once: garbage of size |
| backend/test_frame_consistency.py:578 | test_a_library_built_uniform_frame_and_its_centers_pass | 10 | garbage-in | Over the stack matrix: no stack, a stack, a two-axis stack, forced-larger padding, ranks that vary over |
| backend/test_geometry.py:419 | test_uniform_with_forced_padding | 1 | padding-mention |  |
| backend/test_geometry.py:456 | test_against_dense | 3 | garbage-in |  |
| backend/test_geometry.py:523 | test_uniform_against_ragged | 10 | garbage-in |  |
| backend/test_linalg.py:440 | test_garbage_changes_nothing | 12 | garbage-in | The junk entries are masked at entry: garbage there gives the bitwise result of zeros there. |
| backend/test_optimizers.py:1529 | test_point_data_reads_garbage_padding_as_nothing | 10 | garbage-in | D1: the uniform geometries' point_data is the point's .data with the geometry's own shape and POINT masks, so |
| backend/test_optimizers.py:700 | test_uniform_point_norm_sq_garbage_robust | 5 | garbage-in | S3/§7: the uniform manifold point_norm_sq equals ‖X‖²_HS and is robust to garbage in the input |
| backend/test_padded_start.py:1002 | test_the_uniform_helper_ignores_garbage_in_the_old_centers | 3 | garbage-in |  |
| backend/test_padded_start.py:973 | test_a_stack_and_garbage_in_the_old_point | 5 | garbage-in | C = (2,), both layers through the members with a fixed hint (one tensor projected at each frame); on the |
| backend/test_uniform_curvature.py:1000 | test_garbage_in_the_frame_padding | 13 | garbage-in |  |
| backend/test_uniform_curvature.py:1253 | test_tied_lift_factors_per_element | 4 | garbage-in |  |
| backend/test_uniform_curvature.py:1279 | test_lift_and_transpose_per_element | 5 | garbage-in |  |
| backend/test_uniform_curvature.py:1361 | test_garbage_in_the_companion_padding | 19 | garbage-in+zero-check | The padded ``s_g`` levels are zeroed by the masks: finite garbage in every padded slot of the uniform |
| backend/test_uniform_curvature.py:1529 | test_garbage_in_the_frame_padding | 14 | garbage-in | Garbage in EVERY padded slot of the frame's four supercores (the companion is rebuilt from the dirty frame |
| backend/test_uniform_curvature.py:1546 | test_the_frame_masks_at_tt_slack_through_the_model | 4 | garbage-in | m29 on the shared geometry: at a TIED TT-slack point the kind and the geometry hold the POINT's masks (a |
| backend/test_uniform_curvature.py:1711 | test_against_the_dense_lagrangian_hessian | 4 | garbage-in | ``Pi_sh L^T H_lag L Pi_sh`` with ``H_lag`` the exact dense core-coordinate Hessian of the Lagrangian |
| backend/test_uniform_curvature.py:278 | test_per_element_vs_ragged | 9 | garbage-in |  |
| backend/test_uniform_curvature.py:341 | test_per_element_vs_ragged | 5 | garbage-in |  |
| backend/test_uniform_curvature.py:405 | test_per_element_vs_ragged | 3 | garbage-in |  |
| backend/test_uniform_curvature.py:523 | test_per_element_vs_ragged | 6 | garbage-in |  |
| backend/test_uniform_curvature.py:661 | test_the_frame_masks_at_tt_slack_through_the_model | 5 | garbage-in | m29 for the GEOMETRY members too (S8 review): at TT slack the kind and the geometry hold the POINT's masks |
| backend/test_uniform_curvature.py:817 | test_garbage_in_the_frame_padding | 16 | garbage-in | Garbage in EVERY padded slot of the frame's four supercores -- on the corewise frame ``(B, G, G, G)`` that |
| backend/test_uniform_padded_frame.py:188 | test_the_zero_tensor_padded_with_garbage | 2 | garbage-in+zero-check | The empty frame scattered at widths (1, 2, 3, 2): A-blocks of junk only, the split (2, 3). |
| backend/test_uniform_padded_frame.py:209 | test_garbage_changes_nothing | 6 | garbage-in | The same old frame with zeros instead of garbage in its junk entries: the bitwise same output. |
| backend/test_uniform_padded_frame.py:414 | test_garbage_changes_nothing | 6 | garbage-in | Zeros instead of garbage in every junk entry of the frame and the variations: the bitwise same output. |
| backend/test_uniform_padded_frame.py:633 | test_masks_entries_and_junk | 2 | garbage-in |  |
| test_corewise.py:101 | test_no_mask_is_todays_code | 1 | garbage-in+nan/inf | ``mask=None`` and no keyword give bitwise today's values: the formulas of the code before ``mask=``. |
| test_corewise.py:121 | test_equal | 7 | garbage-in+nan/inf |  |
| test_corewise.py:83 | test_reductions_against_the_real_entries | 8 | garbage-in |  |
| test_data_preparation.py:649 | test_the_corruption_helper_reaches_only_the_padding | 9 | garbage-in+zero-check | The garbage must not touch a real entry (else the garbage test below proves nothing), and must change |
| test_data_preparation.py:661 | test_equal_to_ragged_on_real_parts_with_exact_masks_and_garbage_in_the_padding | 9 | garbage-in+zero-check |  |
| test_data_preparation.py:693 | test_packed_scales_are_the_ragged_ones | 9 | garbage-in+zero-check | ``scales`` packed to ``(d, N)`` gives the result of the ragged sequence on the real parts, also with |
| test_dispatch.py:3187 | test_uniform_padded_frame_dispatch | 4 | garbage-in+zero-check | The uniform seeded start: numpy supercores in -> numpy out, jax in -> jax out, the masks host numpy either |
| test_engine_data_space.py:596 | test_finite_junk_in_the_padding_of_y_and_the_full_weight | 10 | garbage-in | Packed ``y`` and full weight (``W`` of 1) with finite junk in their padding, and a block weight (drawn at |
| test_equality_semantics.py:198 | test_corewise_equal_ignores_the_padding | 6 | garbage-in |  |
| test_equality_semantics.py:221 | test_masked_allclose_ignores_the_padding | 6 | garbage-in |  |
| test_equality_semantics.py:230 | test_tangent_reductions_ignore_the_padding | 8 | garbage-in | ``UT3Tangent.corewise_inner`` / ``corewise_norm`` / ``allclose`` (through ``utv_corewise_inner``, which |
| test_equality_semantics.py:52 | test_train_tensor_equality_is_gauge_and_padding_invariant | 2 | padding-mention |  |
| test_fitting.py:712 | test_a_frame_differing_only_in_its_padding_is_the_model_s_frame | 2 | garbage-in |  |
| test_fitting.py:723 | test_a_frame_differing_only_in_its_padding_under_jit | 2 | garbage-in |  |
| test_frame_variations_format.py:123 | test_t3frame_validate_raises | 6 | garbage-in |  |
| test_frame_variations_format.py:146 | test_t3variations_validate_raises | 5 | garbage-in |  |
| test_jet_contract.py:241 | test_slots_beyond_the_box_are_not_read | 3 | garbage-in+nan/inf | NaN in every slot beyond the box, on every jet operand: the result is bit for bit the result with those |
| test_jets.py:698 | test_the_refusals | 9 | garbage-in | Every refusal of the four converters (``k6/prose_edits.md`` §0, rows J1 to J5 and J7): the exception type and |
| test_optimizers_frontend.py:326 | test_regularizer_matches_ragged_and_garbage_robust | 8 | garbage-in+zero-check | S3: identity regularization on the uniform layer (1) matches the ragged reg fit exactly (the |
| test_oracle_data_space.py:394 | test_garbage_in_the_packed_padding_changes_nothing | 7 | garbage-in | Uniform (packed, then finite garbage written into the padding of the sample, ``y`` and the full weight) |
| test_packed_frontend.py:155 | test_allclose_is_the_norm_test_on_the_real_slots | 5 | garbage-in |  |
| test_packed_frontend.py:169 | test_pickle | 3 | garbage-in | A round trip keeps the mode sizes, the stored bytes and the real slots, with junk in the padding. |
| test_packed_frontend.py:278 | test_ut3_methods | 4 | garbage-in+zero-check |  |
| test_packed_frontend.py:331 | test_ut3tangent_methods | 3 | garbage-in+zero-check |  |
| test_packed_frontend.py:439 | test_pack_against_hand_packing_and_unpack_round_trips | 3 | garbage-in+zero-check |  |
| test_packed_frontend.py:485 | test_take_n_measurements_and_data_metric | 3 | garbage-in+zero-check |  |
| test_packed_frontend.py:69 | test_pack_against_hand_padding | 1 | padding-mention |  |
| test_packed_frontend.py:923 | test_a_uniform_probe_model | 3 | garbage-in+zero-check |  |
| test_packing.py:146 | test_every_padded_slot_is_exactly_plus_zero | 0 | padding-mention |  |
| test_sampling_definitions.py:2027 | test_input_slots_beyond_the_box_change_nothing | 4 | garbage-in+nan/inf | NaN in every input slot beyond the box: the jets are bit for bit those of the inputs cut to the box. |
| test_sampling_uniform.py:330 | test_the_covering_design_value_by_value | 5 | garbage-in | The covering design with one junk value in every padded slot of every input: ``0`` and ``1e3``, each |
| test_sampling_uniform.py:408 | test_held_variables_with_garbage_padding | 4 | garbage-in | Held ``mu``, ``r`` and ``z`` with garbage in their padding give the clean outputs, ``f`` included. |
| test_sampling_uniform.py:505 | test_without_the_directions_and_exit_masks_the_padding_is_not_zero | 6 | garbage-in+zero-check | The directions' masks are the first layer: with them alone (no exit mask) everything is right; without them |
| test_sampling_uniform.py:518 | test_without_the_sample_and_exit_masks_the_padding_is_not_zero | 7 | garbage-in+zero-check | The masks are layered: the exit mask is the second layer behind the sample's mask on ``N`` (with the sample |
| test_sampling_uniform.py:700 | test_float_0_1_masks_are_the_boolean_masks | 8 | garbage-in | Decision 153: masks given as float 0/1 arrays (a backend user's; the frontend refuses them) act as the |
| test_sharing.py:1238 | test_garbage_robust_tangent_ops | 14 | garbage-in |  |
| test_sharing.py:1557 | test_uniform_twin_masked_and_garbage_robust | 4 | garbage-in |  |
| test_sharing.py:1646 | test_grouped_ut3svd_garbage_robust | 9 | garbage-in |  |
| test_sharing.py:1704 | test_uniform_checker_per_element_and_safe_mode | 4 | garbage-in |  |
| test_sharing.py:1898 | test_garbage_robust_stacked | 5 | garbage-in |  |
| test_uniform_frame_variations_format.py:101 | test_apply_masks_zeros_padding | 1 | zero-check |  |
| test_uniform_frame_variations_format.py:1199 | test_orthogonal_representations_garbage_robust | 2 | garbage-in |  |
| test_uniform_frame_variations_format.py:1213 | test_frame_methods_garbage_robust | 3 | garbage-in |  |
| test_uniform_frame_variations_format.py:1226 | test_frame_to_t3frame_stacked_garbage_robust | 2 | garbage-in |  |
| test_uniform_frame_variations_format.py:1232 | test_variations_garbage_robust | 4 | garbage-in |  |
| test_uniform_frame_variations_format.py:241 | test_apply_masks_zeros_padding | 1 | zero-check |  |
| test_uniform_frame_variations_format.py:473 | test_from_t3frame_extra_padding_still_roundtrips | 2 | padding-mention |  |
| test_uniform_frame_variations_format.py:693 | test_sum_stack_over_varying_masks_ignores_garbage | 8 | garbage-in |  |
| test_uniform_frame_variations_format.py:743 | test_randn_zero_padding_keyword | 9 | garbage-in+zero-check | randn / randn_like: by default the padding is exactly zero; with zero_padding=False it is the raw draw |
| test_uniform_manifold.py:1286 | test_randn_zero_padding_keyword | 12 | garbage-in+zero-check | randn / randn_like of the uniform geometries (plain and shared): by default the padding is exactly zero; |
| test_uniform_manifold.py:1543 | test_stack_tangents_and_garbage_padding | 7 | garbage-in |  |
| test_uniform_manifold.py:226 | test_same_frame_ignores_padding | 5 | garbage-in |  |
| test_uniform_manifold.py:291 | test_corewise_norm_ignores_garbage_padding | 10 | garbage-in |  |
| test_uniform_manifold.py:318 | test_ufv_corewise_inner_garbage_robust | 5 | garbage-in |  |
| test_uniform_manifold.py:762 | test_tangent_to_ut3 | 4 | garbage-in |  |
| test_uniform_manifold.py:772 | test_retract | 4 | garbage-in |  |
| test_uniform_manifold.py:780 | test_gauge | 4 | garbage-in |  |
| test_uniform_manifold.py:790 | test_gauge_residual | 4 | garbage-in |  |
| test_uniform_manifold.py:798 | test_project | 4 | garbage-in |  |
| test_uniform_probing.py:596 | test_forward_garbage_robust | 2 | garbage-in |  |
| test_uniform_probing.py:608 | test_transpose_garbage_robust | 7 | garbage-in |  |
| test_uniform_probing.py:648 | test_corewise_garbage_robust | 2 | garbage-in |  |
| test_uniform_probing.py:682 | test_forward_garbage_robust | 2 | garbage-in |  |
| test_uniform_probing.py:695 | test_transpose_garbage_robust | 7 | garbage-in |  |
| test_uniform_probing.py:730 | test_corewise_garbage_robust | 2 | garbage-in |  |
| test_uniform_probing.py:890 | test_tangent_transposes | 8 | garbage-in |  |
| test_uniform_probing.py:956 | test_corewise_transposes | 5 | garbage-in |  |
| test_uniform_tucker_tensor_train.py:473 | test_randn_padding_is_masked | 4 | garbage-in+zero-check |  |
| test_uniform_tucker_tensor_train.py:649 | test_squash_and_arithmetic_are_garbage_robust | 4 | garbage-in |  |
| test_uniform_tucker_tensor_train.py:80 | test_padding_is_dont_care | 6 | garbage-in |  |
| test_uniform_weighted.py:189 | test_garbage_padding_is_inert | 15 | garbage-in | The contract says padding is don't-care, so large-finite garbage in the WEIGHT's padding must |
| test_uniform_weighted.py:214 | test_reciprocal_sqrt_match_ragged_and_stay_finite | 5 | garbage-in+zero-check+nan/inf | reciprocal/sqrt match ragged on the real slots AND keep the padding finite. The padding guard is |
| test_uniform_weighted.py:761 | test_reciprocal_padding_is_guarded | 4 | zero-check | Same hazard as the base-point layer, on all four families: naive 1/w on the padding gives inf; |
