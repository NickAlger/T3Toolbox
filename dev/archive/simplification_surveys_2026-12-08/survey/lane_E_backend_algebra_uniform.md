# Lane E: the uniform algebra backend

Files: `t3toolbox/backend/algebra/{ut3_constructors, ut3_conversions, ut3_masking, ut3_operations, ut3_linalg,
ut3_orthogonalization, ut3_svd, utv_operations, ufv_operations, ufv_conversions, ufv_masking}.py`
(4,664 lines; 1,612 lines of code by `functions.csv`), plus the pieces of `base/linalg.py` and `base/common.py`
they call, and the uniform branch of the "shared kernels" `fv_conversions.t3_orthogonal_representations` and
`tt_orthogonalization.tt_left_orthogonalize(pad_masks=)`, which are where much of this lane's padding logic
actually lives.

All paths below are relative to `/home/nick/repos/T3Toolbox/t3toolbox/`. "Code lines" are `functions.csv`'s
`code` column (body after the docstring, no blanks or comments).

Two facts were checked by running code (script: `/tmp/claude-1000/s/525195514197/scratchpad/survey/laneE_check.py`,
a few seconds):

* On a zero-padded warm start (real ranks 2, declared 4, padded 5), `ut3svd` through the **plain** SVD path
  (`ut3svd_supercores(..., content=None)`) gives the same tensor as the pad-safe path (relative error 5e-16
  both), but its cores are **not** left-orthonormal on the real block (max deviation 1.0, against 1e-15 for the
  pad-safe path). `ut3_rank_adjustment_sweep` after either is lossless (1e-15) on that example.
* At the same point, left-orthogonalizing with **plain** SVDs and reading the norm off the last core gives the
  right norm (113.579120102636 vs 113.579120102636).
* `pad_safe_svd` with junk in the input padding returns wrong real singular values (2.30, 1.06, 0.52 become
  6.51, 2.54, 0.48): its input must be zero-padded. Masking its input is therefore a real need.

---

## 1. Map

The uniform layer stores a stack of Tucker tensor trains as two padded arrays (the *supercores*) with a
leading mode axis `d`, plus host boolean masks marking the real slots of every edge. Mathematically each module is:

| Module | Code | What it holds, in terms of the mathematics |
|---|---|---|
| `ut3_masking` | 18 | Build the rank masks from integer ranks (`prefix_mask`), and the one multiply that zeroes a T3's padding (`ut3_apply_masks`). |
| `ufv_masking` | 61 | The same for frames (four supercores) and variations (two), the gauge shift `left[:-1], right[1:]` that turns frame masks into variation masks, and their broadcast over a tangent stack `K`. |
| `ut3_constructors` | 53 | zeros / ones / randn T3s at given (possibly per-element) ranks; save / load. |
| `ut3_conversions` | 92 | ragged ↔ uniform for T3s and T3 weights; `to_dense` (masks, then the shared dense chain). |
| `ufv_conversions` | 153 | ragged ↔ uniform for frames, variations, frame weights; `ut3_orthogonal_representations` (point → orthonormal frame + centers), which calls the shared kernel in `fv_conversions`. |
| `ut3_operations` | 99 | Structural maps (squash tails, reverse, pad ranks, stack/unstack) and the weight algebra on supercores (absorb diagonal edge weights, reciprocal, sqrt, concatenate = direct sum, Kronecker = Hadamard). |
| `ut3_linalg` | 125 | Tensor addition (direct sum), scaling, sum over the stack, Hilbert–Schmidt inner product and norm (with a custom jax derivative), weighted norm/inner, and the core-coordinate gradient and Hessian of `θ ↦ ⟨z, Φ(θ)⟩`. |
| `ut3_orthogonalization` | 120 | The four core-local orthogonalizations (down, up, left, right) on supercores, all SVD-based and pad-safe, plus the orthogonality residual. |
| `ut3_svd` | 373 | The T3-SVD: truncation to max ranks by masks (unshared and grouped/SF-T3), and the minimal-rank reduction sweep. |
| `utv_operations` | 288 | Tangent vectors at a frame: embedding as a doubled-rank T3 (`utv_to_ut3`), retraction (embed + `ut3svd`), corewise retraction and inner product, the two gauge projections, gauge residual, projection of a T3 onto the tangent space, the exact-Hessian lift and its transpose, stack/unstack over `K` and `C`, weighted norm/inner. |
| `ufv_operations` | 230 | Frame/variation stack/unstack, reversal, save/load, the orthogonality and consistency residuals, the zero-point frame, the lift factors (damped pseudo-inverses), and the frame-weight algebra (duplicates of the `ut3_` weight ops for four families). |

How they call each other: everything enters through a mask chokepoint (`ut3_apply_masks`,
`ufv_apply_frame_masks`, `ufv_apply_variations_masks`), then either a d-vectorized `einsum`/`contract`, a
polymorphic ragged kernel (`tt_left_orthogonalize`, `t3_to_dense_chain`, `t3_linalg` inner-product sweeps,
`tt_zipper_*`), or `linalg.pad_safe_svd`. Output masks are rebuilt on the host from integer rank recurrences
(`ranks.py`) via `prefix_mask`. `ut3_svd` uses `ut3_orthogonalization`; `utv_operations` uses `ut3_svd`
(retraction), `ufv_operations` (stacking, lift factors), `ufv_masking`.

---

## 2. Call stacks

**(a) Retraction, the optimizer's per-step cost.** `geometry` → `utv_operations.utv_retract` (utv:333) →
`utv_to_ut3` (utv:188; builds the block-bidiagonal doubled-rank T3, then output-masks it with
`_select_real_slots`, common:871 → `_supercore_real_slots`, common:860, which runs `ut3_apply_masks` on host
`np.ones` of the full supercore shape, then `xnp.where`) → `ut3_svd.ut3svd` (svd:47; entry mask, `_cap_ranks`,
`ut3_make_masks` → `prefix_mask`) → `ut3svd_supercores` (svd:321; `_raw_sweep_step_masks` host recurrence,
svd:284) → `down_orthogonalize_tucker_supercores` (orth:125) → `pad_safe_svd` (linalg:566); →
`tt_right_orthogonalize` (tt_orth:115, *forward only*: reverses and calls) → `tt_left_orthogonalize`
(tt_orth:58) → `xscan(_tt_left_step_pad_safe)` → `pad_safe_svd`; → `xscan(_ut3svd_step_pad_safe)` (svd:238) →
two `pad_safe_svd` per mode → back in `ut3svd`, `ranks.compute_raw_sweep_ranks` recomputes the same recurrence
whole, slice, rebuild masks → `ut3_pad_ranks` (ops:94). About `4d` pad-safe SVDs per retraction, each two
Householder QRs, one small SVD, two argsorts and four gathers (linalg:684-723).

**(b) Frame construction.** `ufv_conversions.ut3_orthogonal_representations` (ufvc:60; entry mask) →
`fv_conversions.t3_orthogonal_representations(uniform_masks=)` (fvc:~120; its uniform branch, fvc:191-263,
recomputes the four rank recurrences of `ranks.compute_orthogonal_representation_ranks` inline) →
`down_orthogonalize_tucker_supercores(row, col, out masks)` → `pad_safe_svd`; `tt_left_orthogonalize(pad_masks=
_tt_left_sweep_pad_masks(...))` → scan of `pad_safe_svd`; `tt_right_orthogonalize(pad_masks=...)` → same;
`up_orthogonalize_tt_supercores(...)` → `pad_safe_svd`; back in `ut3_orthogonal_representations`:
`ranks.compute_orthogonal_representation_ranks` (the same recurrences again) → `ufv_make_frame_masks` (4×
`prefix_mask`) → `ufv_variation_masks`.

**(c) `ut3_norm`.** `ut3_linalg.ut3_norm` (lin:251) → [jax: `_norm_sq_jax` custom_jvp, lin:218] →
`_norm_sq_value` (lin:209, *forward*) → `_ut3_left_orthogonalized` (lin:179, *forward*: two calls) →
`ut3_down_orthogonalize_tucker_cores` (orth:157; entry mask; pad-safe SVD) → `ut3_left_orthogonalize_tt_cores`
(orth:235; entry mask again; pad-safe sweep) → `ut3_norm_orthogonalized` (lin:163; entry mask a third time;
sum of squares of the last core). Three entry masks of the same data, and pad-safe SVDs where a plain SVD gives
the same norm (checked above).

**(d) Corewise inner product (inside CG).** `utv_corewise_inner` (utv:420) → inner `masked()` →
`_supercore_real_slots` (host ones + `ufv_apply_variations_masks`) → `xnp.where` on both operands → sum.
Masking by selection, where one multiply on one operand suffices for finite junk.

**(e) Exact-Hessian lift (inside CG).** `utv_corewise_lift` (utv:673) → `_check_uniform_lift_factors` →
`ufv_apply_variations_masks` (entry) → two `contract`s → `_tie_group_slices` → `_masks_over_stack` →
`ut3_apply_masks` (exit). The factors it multiplies by were already masked once per frame in
`ufv_lift_factors` (ufvo:607, 620), so both the entry and the exit mask here are redundant for the real entries.

---

## 3. Findings

### Summary

| id | cat | one line | rough size | conf. |
|---|---|---|---|---|
| E1 | 2ii/2iv/III | Pad-safe SVD in `ut3svd` and in the norm/inner orthogonalizations serves only the *gauge* (orthonormal real blocks at rank-deficient points); the tensor is the same with a plain SVD. Its twin code paths make `ut3_svd` 2-3× its ragged size and cost 2-3× per SVD in every retraction. | ~145 code lines in `ut3_svd`, ~20 in `ut3_orthogonalization`; a per-step speed gain | high (math, checked) / medium (perf) |
| E2 | 2ii | `out_mask` threading exists to keep the chain of pad-safe SVDs clean for the next one's zero-padding precondition; masking inside `pad_safe_svd` removes it. | ~25 lines, 3 signatures, 1 mask stack | high |
| E3 | 2ii | Output re-masking (cleaning the padding of results): ~15 sites. | ~15 multiplies/wheres, 2 helpers | high |
| E4 | 2ii | Masking by selection (`where`) instead of multiplication exists only for non-finite junk: `_select_real_slots`, `_supercore_real_slots` (as a masker), `_zero_the_padding`, the inline `where` in `utv_corewise_inner`. | 3 helpers (~20 lines), 5 sites | high |
| E5 | 2ii | Double `where` in `_ut3_map_real_weights`/`_ufv_map_real_weights`: one `where` keeps the padding finite; the second only makes it a canonical 0. The two helpers are also duplicates. | ~10 lines | high |
| E6 | 2ii | Within the SVD scan steps, only the singular values need the truncation mask; the `U` and `Vt` masks clean output padding or are redundant. | 4 multiplies/step × 4 step bodies | high |
| E7 | 1 | Rank recurrences computed twice: whole in `ranks.py` (for output masks) and step by step in `ut3_svd`/`fv_conversions` (for pad-safe step masks). | ~60 lines | high |
| E8 | 1/3 | `ut3svd_supercores`'s plain (`content=None`) path and `squash_tails_first` exist only for a direct test ("exported-but-uncalled"). | ~60 lines if E1 not taken | high |
| E9 | 1 | Stack/unstack machinery (`*_leaf_structure`, `_first_data_leaf` ×2, `_pair_leaves`, `_depth_to_pair`, `ufv_*stack_axes`, `tree_depth_of_tree_over_leaf`) exists because the int-tuple `shape` inside `.data` trips the generic tree walker. | ~90 code lines | medium |
| E10 | 1 | `ut3_*_weights` and `ufv_*_weights` are the same per-family elementwise ops written twice (reciprocal, sqrt, concatenate, kronecker, map). | ~35 lines | high |
| E11 | 2iii/2i | `_real_rcond`, `_real_values`, `_real_group_levels` in the lift factors reproduce the ragged pseudo-inverse clip at the *real* dimensions so the two layers keep "exactly the singular values the ragged one keeps". | ~20 lines | medium |
| E12 | 1 | `utv_sum_tangent_stack` and `ufv_variations_sum_stack` are one operation (sum over stack axes, OR the masks) written twice; only one masks on entry. | ~12 lines | high |
| E13 | 1 | The uniform branch of `fv_conversions.t3_orthogonal_representations` is a second function interleaved into the shared kernel by `if uniform_masks is None/else` (4 branches). | ~45 lines | medium |
| E14 | 3 | Tests-only or internal-only public functions: `ut3_inner_product_corewise_transpose`, `ut3_inner_product_corewise_hessian` (0 library callers), `ut3svd_supercores` (exported, called only internally and by one test), `ut3_norm_orthogonalized`, `ut3_inner_product` (internal only), `tree_depth_of_tree_over_leaf`. | small | high |
| E15 | 1 | The "broadcast a `C` mask over `K`" idiom is written four times in `utv_operations` (233, 365, 410, and `_masks_over_stack`). | ~15 lines | high |
| E16 | III | Redundant repeated masking of the same data along one call chain (norm path: 3×; projection: frame masked twice; lift: entry mask after masked factors). | small, per-call work | high |

### E1. Pad-safety is a frame property; `ut3svd` and the norm path do not need it

*Category*: 2ii / 2iv; performance (III). *Confidence*: high on the mathematics (checked on a zero-padded warm
start), medium on the size of the speed gain (analytical, not measured).

*Where*: `backend/algebra/ut3_svd.py` 238-281 (`_ut3svd_step_pad_safe`), 284-318 (`_raw_sweep_step_masks`),
367-391 (the `content` branch of `ut3svd_supercores`), 449-475 (`_ut3svd_shared_step_pad_safe`), 524-561 and
the `if ph is None` branches at 563-578, 602-619, 628-637, 654-660 (`_ut3svd_shared_supercores`);
`ut3_orthogonalization.py` 157-260 (the four `ut3_*_orthogonalize_*` always pass masks); `ut3_linalg.py` 179-192
(`_ut3_left_orthogonalized` → pad-safe sweeps for the norm).

*What is there*. Every SVD in `ut3svd` and in the four core-local orthogonalizations goes through
`pad_safe_svd`, fed per-step row/column masks from host recurrences. `ut3_svd.py` therefore carries two scan
bodies of each kind (plain and pad-safe, identical except the SVD call and four extra `xs`), and every phase of
the grouped sweep is written as `if ph is None: plain else: pad-safe`.

*Why it may be more than needed*. A plain SVD of a zero-padded matrix already gives the right singular values and
right singular vectors for every nonzero σ, supported on the real rows (they lie in the column space). The only
difference is at exact-zero σ inside the kept rank: the completion columns may sit on padded rows. Those columns
carry zero weight into the next core (the remainder `diag(s) Vᵀ` is zero there), so **the represented tensor,
and anything read from it, is unchanged**. What breaks is that the masked real block of the output core is not
orthonormal. That matters only where the output is *used as an orthonormal basis*:

* frames (`ut3_orthogonal_representations`) — needed, and it always runs its own pad-safe sweeps;
* `ut3svd_orthogonal_representations` (frontend, uniform_frame_variations_format.py:1449) passes a `ut3svd`
  result as a frame with `already_left_orthogonal=True` — the one library consumer that needs `ut3svd`'s
  output to be orthonormal at rank-deficient points (0 library callers of it besides `__init__`; tests in 3
  files);
* the frontend's `left_orthogonalize()` etc. (uniform_tucker_tensor_train.py:1114-1126) promise a gauge to a user.

It does not matter for: truncation (`UniformTuckerTensorTrain.t3svd`), retraction (`utv_retract` → `ut3svd`;
the optimizer rebuilds the next frame from scratch with `ut3_orthogonal_representations`, geometry.py:879, never
with `already_left_orthogonal=True`), the norm and inner product (checked: plain SVDs give the same norm).

*Options*.
1. `ut3svd` and `_ut3_left_orthogonalized` use plain `xnp.linalg.svd`; delete the pad-safe step bodies, the
   step-mask recurrences, the `content=` parameter and every `ph` branch. `ut3svd_orthogonal_representations`
   drops `already_left_orthogonal=True` (one extra pad-safe sweep, once per call, outside any loop). After:
   `ut3svd_supercores` is the orthogonalize-then-scan of today's `content is None` path (about 30 code lines);
   `_ut3svd_shared_supercores` loses ~60 of its 137 lines.
2. Keep pad-safety but delete the plain twins instead (E8): smaller gain (~60 lines), no speed gain.

*What would be lost, and risk*. `ut3svd`'s output would be "left-orthogonal on the content-carrying columns"
rather than on the whole kept rank at a rank-deficient input (exactly a zero-padded warm start). A user who takes
`ut3svd` output as a frame by hand would get a non-orthonormal frame there. `ut3_rank_adjustment_sweep`'s
losslessness after a plain `ut3svd` held on one example; not proven in general (§6). Performance: a gain in the
compiled program — per SVD, two QRs, two argsorts and four gathers fewer (linalg:684-723) — in the step that
every optimizer iteration runs.

*Size*. ~145 code lines in `ut3_svd.py` (of 373), ~10 in `ut3_orthogonalization`/`ut3_linalg`; tests: the
`ut3svd` pad-safety tests in `test_uniform_frame_variations_format.py` (around line 1071) would move to the frame
function.

*The question for Nick*. Which outputs promise an orthonormal basis on their real block, and which promise only
the tensor? Proposed principle: **pad-safe SVD exactly where the result is a frame (an orthonormal basis that later
mathematics relies on); plain SVD wherever only the represented tensor matters.** This settles `ut3svd`, the norm,
`rank_adjustment`, and the frontend `*_orthogonalize` methods in one ruling.

### E2. `out_mask`: a cleanliness invariant threaded along the pad-safe chain

*Category*: 2ii. *Confidence*: high.

*Where*: `ut3_orthogonalization.py` 131, 149-150, 176, 188, 205-206, 229; `tt_orthogonalization.py` 47, 53 (the
`outs` member of `pad_masks`); `_tt_left_sweep_pad_masks` orth:100-122 (builds the third mask stack);
`fv_conversions.py` 228, 263; `ut3_svd.py` 385, 572.

*What is there*. After each pad-safe SVD, the "don't-care" columns of `U` beyond the output rank are multiplied
by zero (`U = U * out_mask[..., None, :]`). The comments say why: "keeps the pushed chain bitwise-clean for the
next step's pad-safe SVD" (tt_orth:44-45; fvc:195-196).

*Why it may be more than needed*. `pad_safe_svd` requires zero padding in its input (checked: junk changes the
real singular values). In a sweep, the next SVD's input contains the previous `U` (the right sweep runs over the
left sweep's cores), so the chain must stay clean — that is the real reason for `out_mask`. It is a
junk-in-clean-out invariant maintained by every caller to satisfy one function's precondition. If
`pad_safe_svd` masks its own input (one multiply by `row_mask ⊗ col_mask`, which it already receives), no caller
needs to keep anything clean, and the `out_mask` parameters, the `outs` stack and the `out_mask=` arguments go.

*Options*. Sketch in §7, sketch D. The masks inside a scan are traced slices; a multiply by them is fine.

*What would be lost*. Clean padding in frame supercores (the completion columns beyond the rank would hold pad
coordinate vectors). Every consumer I read masks frames on entry (`utv_*`, `ufv_lift_factors`, residuals; the
sampling engine per `uniform_polymorphism.md`). Not checked: every frontend and geometry consumer of frames.
Performance: neutral (one multiply added inside `pad_safe_svd`, one removed per site).

*Size*. ~25 lines and three signatures. Test code: any test asserting frame padding is exactly zero.

### E3. Output re-masking

*Category*: 2ii. *Confidence*: high.

*Sites* (each zeroes the padding of a result; real entries do not depend on it):
`ut3_constructors.py:106` (`_ut3_constant`), `ut3_linalg.py:358` and `:423` (gradient/Hessian outputs),
`utv_operations.py:328-329` (`utv_to_ut3`), `:415-416` (`utv_corewise_retract`), `:731` (lift), `:757` (lift
transpose), `ufv_operations.py:607, 608, 620, 621` (pinvs and svals re-masked), `ut3_svd.py:124-125, 400, 596,
643, 664` (reported spectra), `ut3_orthogonalization.py:240, 253` (Tucker supercore returned masked "too").

*Why*. With entry masking wherever a reduction happens, junk in an output's padding never reaches a real entry.
Two cases deserve a word: the corewise gradient/Hessian (`ut3_linalg` 358, 423) — the re-mask is also the chain
rule through the entry mask (the gradient with respect to a padded raw slot is mathematically zero), so it
matters to a consumer that treats a supercore as a flat vector (optax over raw supercores). And the reported
singular values: a consumer reading `min(s)` must mask anyway (the docstring at ufvo:551-553 says the geometry
does).

*Options*. Delete each; e.g. `utv_corewise_retract` ends `return (bcast_sc(down_sc) + dB, bcast_sc(G_sc) + dG,
shape, masks)`; `utv_to_ut3` drops its last two statements.

*Lost*. Clean padding of outputs; tests asserting it (~40 test sites across the repo mention exact-zero padding,
not all in this lane). Performance: a small gain (fewer elementwise passes; the `where` in `_select_real_slots`
also materializes a full-shape mask).

*Question for Nick*. The gradient case: is a raw-supercore gradient a "result whose padding is junk", or the
derivative with respect to every stored number (where the padding entries are mathematically zero)? The answer
settles `ut3_inner_product_corewise_transpose`, the Hessian, and any future gradient on supercores.

### E4. Masking by selection exists only for non-finite junk

*Category*: 2ii. *Confidence*: high.

*Where*: `base/common.py:860-880` (`_supercore_real_slots`, `_select_real_slots`); `ufv_operations.py:307-316`
(`_zero_the_padding`, a second copy of the same idea), used at 334, 429; `utv_operations.py:439-441`; also used
in geometry.py, uniform_manifold.py, uniform_frame_variations_format.py (not in this lane).

*What is there*. Build host `np.ones` of the full supercore shape, run the multiply chokepoint on them to get a
boolean array, then `xnp.where(mask, x, 0)`. For finite junk this equals `ut3_apply_masks(x)` exactly (the
docstring's "real slots returned bitwise unchanged" holds for a multiply by 1.0 too). The only difference is
`nan`/`inf` in the padding, which is undefined behaviour under 2ii.

*Options*. Replace each use by the matching `*_apply_*masks` call; delete `_zero_the_padding` and
`_select_real_slots`. `_supercore_real_slots` stays only if the frontends' `mask=` arguments need boolean arrays
(not in this lane). Sketch C in §7.

*Lost*. Robustness to `nan`/`inf` in the padding (ufvo:354-356 advertises "a `nan` or an `inf` there included").
Performance: a gain (no full-shape host boolean constant per call; a multiply instead of a select).

### E5. The double `where` in the weight maps

*Category*: 2ii (and E10 duplication). *Confidence*: high.

*Where*: `ut3_operations.py:271-296`, `ufv_operations.py:817-833`.

*What is there*. `neutral = where(m, w, 1.0); return where(m, fn(neutral), 0.0)`.

*Why*. The inner `where` is needed: `1/0 = inf` in the padding would make `0 × inf = nan` in later multiply-masks,
and the gradient through `sqrt` at 0 is infinite. The outer `where` only turns `fn(1) = 1` into a canonical 0.

*Option*. `return fn(xnp, xnp.where(m, w, 1.0))` — padding ends at `fn(1)`, finite; the gradient at padded slots is
0 (the `where` selects a constant). One function serves both layers (sketch B).

### E6. In the T3-SVD scan steps only the singular values need the truncation mask

*Category*: 2ii; performance. *Confidence*: high.

*Where*: `ut3_svd.py` 220-222, 229-231 (`_ut3svd_step`), 266-268, 275-277 (pad-safe twin), 440-442, 469-471
(shared steps).

*What is there*. After each SVD: `U *= mask`, `ss *= mask`, `Vt *= mask`.

*Why*. Truncation is `ss *= mask`: the next matrix is `U·diag(ss)` and the carry is `diag(ss)·Vt`, so masked `ss`
alone removes the truncated directions. `U *= mask` and the Tucker-step `Vt *= mask` only clean the output
padding; the TT-step `Vt *= mask` (231, 277, 442, 471) is fully redundant (`Y_next = ss[:, None] * Vt`). The
exception is phase 3 of the grouped sweep (ut3_svd:642): there `Y` is applied directly (no `ss` in the product),
so `Y *= group_mask` is the truncation and stays.

*Option*. Keep only the `ss` multiplies (sketch A). Performance: small gain (fewer elementwise ops per scan step).

### E7. Rank recurrences computed twice

*Category*: 1. *Confidence*: high.

*Where*: `fv_conversions.py:207-215` recomputes `ranks.compute_orthogonal_representation_ranks` (ranks.py:611),
which `ufv_conversions.py:111` then calls; `ut3_svd.py:284-318` (`_raw_sweep_step_masks`) recomputes
`ranks.compute_raw_sweep_ranks` (ranks.py:525) step by step, which `ut3svd` then calls whole (svd:101, 108); the
grouped sweep recomputes its four phase recurrences inline (svd:527-561); `ut3_orthogonalization.py:81-97`
(`_left/_right_orthogonalized_tt_ranks`) are the one-sweep versions.

*Why*. The pad-safe SVDs need per-step masks; the output masks need final ranks; both come from the same
recurrence, written twice. If E1 is taken, the step-mask copies in `ut3_svd` disappear with the pad-safe path;
the frame construction still needs both, and could take its per-step masks from one function that returns the
intermediate ranks (the four lists `down, left, right, up`) instead of recomputing them.

*Size*. ~60 lines (40 vanish with E1).

### E8. Paths kept only for a direct test

*Category*: 1/3. *Confidence*: high.

*Where*: `ut3_svd.py` 197-235 (`_ut3svd_step`), 421-446 (`_ut3svd_shared_step`), the `content is None` /
`ph is None` branches, `squash_tails_first`. Library callers of `ut3svd_supercores`: only `ut3svd` and
`_reduce_left_to_right`, always with `content=` (svd:98-100, 181-183). Tests: one class,
`tests/test_uniform_tucker_tensor_train.py:916` ("Direct test for the exported-but-uncalled `ut3svd_supercores`").
Examples/docs: `docs/naming_conventions.md:208` mentions the name.

*Option*. Whichever of E1's options is taken, one of the two twin paths goes. Without E1: delete the plain path
(~60 lines) and `squash_tails_first`.

### E9. Stack/unstack machinery around the int-tuple `shape`

*Category*: 1. *Confidence*: medium (the machinery is shared with `stacking.py`, not in this lane).

*Where*: `ut3_operations.py` 54-69, 124-191; `ufv_operations.py` 99-195; `utv_operations.py` 58-157. About 90
code lines.

*What is there*. Comments at ops:57-60, 64-66, ufvo:105-107, utv:76-77, 95-96 all say the same thing: the
generic tree walker would recurse into the `shape` tuple, so each layer has leaf templates, a manual drill to the
first leaf, separate stacking of supercores and masks (so host masks are not promoted to jax), and pair/unpair
helpers.

*Option*. Unstack by plain indexing on the stack axis, as `ut3_to_t3` already does (ut3_conversions:168-177:
loop over axis 1, recurse). Stack by `xnp.stack` of the supercores and `np.stack` of the masks. One
`unstack(data, n_supercores, axes)` / `stack(tree, n_supercores, axis_start)` pair for T3, frame and variations.
Host-side either way; no compiled-program change.

*Question*. Not one for Nick unless he wants to rule on `.data` carrying `shape` (the root cause).

### E10. The weight algebra written twice

*Category*: 1. *Confidence*: high.

*Where*: `ut3_operations.py` 271-403 vs `ufv_operations.py` 817-884: map-real-weights, reciprocal, sqrt,
concatenate (direct sum), Kronecker (Hadamard; the `kron_last` helper is defined twice, ops:394, ufvo:878).

*What*. A weights `.data` is a tuple of families (2 or 4) and a tuple of masks; every op acts family by family.
One set of functions over `(families, masks)` serves both. Callers: `ufv_concatenate_weights`,
`ufv_kronecker_weights`, `ufv_sqrt_weights` one library reference each (the frontend); `ut3_kronecker_weights`
has no uniform T3 product to pair with (its docstring, ops:388-390).

### E11. Reproducing the ragged clip at the real dimensions

*Category*: 2iii (exact agreement with ragged). *Confidence*: medium.

*Where*: `ufv_operations.py` 494-514 (`_real_rcond`, `_real_values`), 605, 608, 618, 621; 627-644
(`_real_group_levels`), 713-715.

*What*. The pseudo-inverse clip `eps · max(m, n)` is evaluated at each block's real `(m, n)` per stack element, so
the uniform lift "keeps exactly the singular values the ragged one keeps".

*Why it may be more than needed*. Using the padded dimensions gives a slightly larger clip (by the ratio of padded
to real sizes), which can only drop more roundoff-level singular values — no less stable. The padded singular
values of a masked block are exactly zero and are clipped either way. `_real_values` only zeroes reported values
(E3). The tied filter's `* real` (715) is belt-and-braces with the clip; keep it, it is cheap and a padded
roundoff σ with an undamped filter would be catastrophic.

*Option*. `rcond = eps · max(M, N)` at the padded sizes, or pass `rcond=None` through to
`damped_pseudo_inverse`'s own default. ~15 lines.

*Question*. Is exact agreement of the clip with ragged a requirement, or is "agrees within the tolerance the
clip already implies" enough? (The same question as bitwise agreement, one level softer.)

### E12. Two sums over stack axes

*Where*: `utv_operations.py:160-185` (`utv_sum_tangent_stack`, no entry mask, `axis` within `K`) and
`ufv_operations.py:198-225` (`ufv_variations_sum_stack`, entry mask, `axis` within the whole stack). The entry mask
is needed in the second (a slot real in one element and padding in another becomes real after the OR); the first
gets away without it because masks are constant along `K`. One function (with the entry mask) covers both; the
`K` version is it with `axis` offset. One library caller each (frontend). ~12 lines.

### E13. A second function inside the shared kernel

*Where*: `fv_conversions.py:137-263`. *Category*: 1. *Confidence*: medium.

`uniform_polymorphism.md` presents `t3_orthogonal_representations` as the model of one kernel serving both
layers. In the code, four of its five steps are `if uniform_masks is None: <ragged call> else: <pad-safe uniform
call with host masks>`, plus 25 lines of uniform-only recurrences. It is two functions sharing a skeleton. With E2
(masks no longer need `out_mask`) and E7 (recurrences from `ranks.py`), the uniform branch shrinks to passing
`row/col` masks; whether it then belongs in `ufv_conversions` as its own short sweep or stays as a parameter is a
taste call. Not a removal candidate on its own.

### E14. Public functions with no library caller

| Function | Library callers | Tests | Note |
|---|---|---|---|
| `ut3_linalg.ut3_inner_product_corewise_transpose` (lin:343) | 0 | 2 files | 5 code lines |
| `ut3_linalg.ut3_inner_product_corewise_hessian` (lin:426) | 0 | 2 files | 2 code lines: precompute + from_sweep |
| `ut3_svd.ut3svd_supercores` (svd:321) | internal only | 1 class | see E8 |
| `ut3_linalg.ut3_norm_orthogonalized`, `ut3_inner_product` | internal only | 0 / 1 | in `__all__`; also note the stale docstring at lin:183-189 says "there is no `ut3_norm`/`ut3_inner` twin", but both exist in the same file (lin:251, 269) |
| `ut3_operations.tree_depth_of_tree_over_leaf` (ops:187) | 1 (own) | 0 | unprefixed public name, one line |

### E15. Broadcasting a `C` mask over `K`, four times

`utv_operations.py` 233-235, 365-367, 410-412, and `ufv_masking._masks_over_stack` (209-225) with its public
wrapper `ufv_variation_masks_over_stack` (195-206). The root is that variation masks are stored fully broadcast
over `K + C`. One helper (`_masks_over_stack` already is one) used at all four sites; ~10 lines. Whether masks
should carry `K` at all is a design question outside this lane (the frontend `UT3Variations` masks).

### E16. The same data masked several times along one chain

`ut3_norm`: entry masks at orth:163, orth:240, lin:171 on successive results of each other.
`utv_project_ut3_onto_tangent_space` masks the frame (utv:597), then calls `utv_orthogonal_gauge_projection`,
which masks the frame again (utv:467). `utv_corewise_lift` masks the variations on entry (utv:722) though every
contracted index meets an already-masked factor (`tucker_pinvs`' padded columns and `bond_pinvs`' padded rows
are zero from ufvo:607, 620): per CG iteration, two redundant full passes over a `K`-stacked supercore. Same for
the transpose (utv:748). Principle: **mask the once-per-frame object, not the per-iteration one.** Performance: a
small gain in the CG loop.

---

## 4. The census of padding sites

Reading key: (i) needed for real entries; (ii) only cleans output padding; (iii) only for agreement with ragged or
another path; (iv) cannot tell / serves the gauge.

| Function | Line | What it does | Why | Minimum / without it |
|---|---|---|---|---|
| `ut3_masking.ut3_apply_masks` | 81-88 | the multiply chokepoint | mechanism | — |
| `ufv_masking.ufv_apply_frame_masks`, `ufv_apply_variations_masks` | 135-138, 186-187 | same for frames/variations | mechanism | — |
| `ut3_constructors._ut3_constant` | 106 | zero padding of a new T3 | ii | return the built arrays |
| `ut3_conversions.t3_to_ut3`, `ufv_conversions._pad_stack`, `t3weights_to_ut3weights` | 78-79, 46, 227 | pad with 0 | natural fill (any finite fill works) | keep, it is the cheapest construction |
| `ut3_conversions.ut3_to_dense` | 120 | entry mask | i (contracts padded rank axes) | masking the TT supercore alone suffices (its `n` axis meets the Tucker rows; the `N` padding is sliced off); not worth changing |
| `ut3_operations.ut3_squash_tails` | 84 | entry mask of both supercores | i for the two boundary bonds (sums over every slot); ii for the rest | mask `tt[0]`'s left bond and `tt[-1]`'s right bond only |
| `ut3_operations._ut3_map_real_weights` | 291 | `where(m, w, 1)` | i (keeps padding finite for later multiply-masks and gradients) | keep |
|  | 292 | `where(m, fn(...), 0)` | ii | delete (E5) |
| `ut3_operations.ut3_absorb_weights`, `ufv_absorb_weights`, concatenate, kronecker | — | no masking, deliberately | correct as is | — |
| `ut3_linalg.ut3_add`, `ut3_sum_stack` | 81-85, 118 | zero off-diagonal blocks | these are *real* zeros of the direct sum, not padding | keep |
| `ut3_linalg.ut3_inner_product` | 146-147 | mask both | i (both sides' bond padding meets in the zipper and the final sum) | keep |
| `ut3_linalg.ut3_norm_orthogonalized` | 171 | entry mask | i (sum of squares) | keep; the two earlier masks in the chain are E16 |
| `ut3_linalg._masked_core_pair` (via transpose, sweep, Hessian) | 333 | mask `z`, `θ` | i | keep |
| `ut3_linalg._masked_directions` | 340 | mask `θ̂` with `θ`'s masks | i (a second derivative multiplies a direction's padded slot into real slots) | keep |
| `ut3_linalg.ut3_inner_product_corewise_transpose` | 358 | re-mask output | ii / chain rule (E3 question) | delete or keep by ruling |
| `ut3_linalg.ut3_inner_product_corewise_hessian_from_sweep` | 423 | re-mask output | ii / chain rule | same |
| `ut3_orthogonalization.ut3_orthogonality_residual` | 51 | entry mask | i (Gram against `diag(mask)`) | keep |
| `ut3_*_orthogonalize_*` | 163, 217, 240, 253 | entry mask | i (SVD input) | keep |
|  | 240, 253 | return the masked Tucker supercore | ii | return it unmasked |
| `down_/up_orthogonalize_*_supercores` | 148, 204 | `pad_safe_svd` | iv (orthonormal real block at rank deficiency); E1 | plain SVD where only the tensor matters |
|  | 150, 206 | `U *= out_mask` | i only to keep the next pad-safe input clean; E2 | mask inside `pad_safe_svd` instead |
| `tt_orthogonalization._tt_left_step_pad_safe` | 52-53 | pad-safe SVD, `out_mask` | iv / chain (E1, E2) | as above |
| `ut3_svd.ut3svd`, `_reduce_left_to_right` | 77, 165 | entry mask | i (SVD input) | keep |
|  | 124-125 | mask reported spectra (grouped) | ii / iii (ragged trims) | delete |
| `ut3_svd._ut3svd_step` and the three other step bodies | 217-219 etc. | pad `U, s, Vt` back to width `n` | essential: fixed shapes under `scan` | keep |
|  | 221, 230, 441, 470 | `ss *= mask` | i: this *is* the truncation | keep |
|  | 220, 229, 440, 469 | `U *= mask` | ii | delete (E6) |
|  | 222 | Tucker-step `Vt *= mask` | ii (cleans `new_B`'s padded rows) | delete |
|  | 231, 277, 442, 471 | TT-step `Vt *= mask` | redundant (`Y = ss·Vt`) | delete |
| `ut3_svd.ut3svd_supercores` | 395-396, 582-583 | pad back to `n` after down-orthogonalization | essential (scan `xs` must match mask widths) | keep |
|  | 399-400, 595-596, 664 | boundary spectra padded and masked | ii (reported values) | keep the pad, drop the mask |
| `ut3_svd._ut3svd_shared_supercores` | 639-642 | pad `Y` and `Y *= group_mask` | i: in phase 3 the masked `Y` is the truncation | keep |
|  | 643 | `ss *= group_mask` | ii (reported) | delete |
|  | 585-591 | copy the group's reference factor to every group mode | not padding: keeps ties exact (mirrors ragged) | keep |
| `ufv_conversions.ut3_orthogonal_representations` | 101 | entry mask | i (`pad_safe_svd` needs zero padding; checked) | keep (or move into `pad_safe_svd`, E2) |
| `fv_conversions.t3_orthogonal_representations` | 225-263 | pad-safe sweeps with `out_mask` | iv (frames need it) / chain (E2) | keep pad-safety; drop `out_mask` |
| `ufv_operations.ufv_variations_sum_stack` | 221 | entry mask | i (masks OR across elements) | keep |
| `ufv_operations.ufv_frame_orthogonality_residual` | 288 | entry mask | i | keep |
| `ufv_operations._zero_the_padding` (consistency residuals) | 315-316, 334, 429 | mask by `where` | i (the residuals contract over padded slots); `where` rather than multiply only for nan/inf (E4) | `ufv_apply_*_masks` |
| `ufv_operations.ufv_lift_factors` | 589 | entry mask of the frame | i (the zipper and centers contract over padded slots) | keep |
|  | 605, 618 | clip at real dimensions | iii (E11) | padded-size clip |
|  | 607, 620 | re-mask pinvs | ii *here*, but it is what makes E16's entry masks in the lift redundant: keep one or the other, the once-per-frame one | keep this one |
|  | 608, 621 | mask reported svals | ii (the consumer masks again) | delete |
| `ufv_operations.ufv_tied_lift_factors` | 715 | filter `* real` | i-ish safety (a padded roundoff σ in an undamped filter would explode; the clip also catches it) | keep |
| `ufv_operations._ufv_map_real_weights` | 830-831 | double `where` | as `_ut3_map_real_weights` | single `where` (E5) |
| `utv_operations.utv_to_ut3` | 249, 252 | zero rows to widen `nU` to `nD` (tied branch) | shape building | keep |
|  | 328-329 | `_select_real_slots` on the output | ii (junk stays in padded slots of the doubled masks; I checked the block/mask pairing) | delete |
| `utv_operations.utv_corewise_retract` | 415-416 | `_select_real_slots` on the output | ii | delete |
| `utv_operations.utv_corewise_inner` | 439-441 | `where`-mask both operands | i (a reduction) | multiply-mask one operand |
| `utv_operations.utv_orthogonal_gauge_projection` | 467 | mask frame | i (`L` and `D` contracted; `L`'s padded bonds multiply the Gram back) | keep |
|  | 468 | mask variations | ii (junk stays in padded slots: every contraction over a variation index meets the masked frame); not checked for the `shared_data` post-pass (`sharing.ufv_share_tucker_variations`, outside this lane) | delete, after checking the shared post-pass |
| `utv_operations.utv_oblique_gauge_projection` | 514 / 515 | mask frame / variations | i / ii (same reasoning) | keep frame mask only |
| `utv_operations.utv_gauge_residual` | 559-560 | mask frame and variations | i (max over all Gram entries and a sum of squares over all slots) | keep |
| `utv_operations.utv_project_ut3_onto_tangent_space` | 597-598 | mask frame and `x` | i; the frame mask is repeated inside the gauge projection (E16) | keep one |
| `utv_operations.utv_corewise_lift` | 722 / 731 | entry / exit mask | redundant given masked factors / ii | delete both (E16) |
| `utv_operations.utv_corewise_lift_transpose` | 748 / 757 | entry / exit mask | redundant / ii | delete both |
| `base/linalg.pad_safe_svd` | 686-723 | pads to trailing pivots, pins, bitwise zero on pads | see §5 | — |
| `base/linalg.pad_safe_pinned_completion` | 1077-1079 | masks its input by `where` | i (it masks its own input: the pattern E2 proposes for `pad_safe_svd`) | multiply would do |

---

## 5. `pad_safe_svd` and friends

**What it guarantees** (linalg:566-723): (a) a genuine economy SVD of the padded matrix; (b) the first `q =
min(n_real, m_real)` triplets are an SVD of the real block, with `U[:, :q]` bitwise zero on padded rows and
`Vt[:q]` bitwise zero on padded columns, *including the completion directions at zero singular values*; (c)
`ss[q:] == 0` exactly; (d) no rank tolerance; (e) deterministic (fixed Haar sketch); (f) masks may be traced
(runtime `argsort` and gathers). Precondition: zero padding in the input (checked: junk changes the real σ).

**What callers need for correct real entries.**

| Guarantee | Needed? | By whom |
|---|---|---|
| (b) completions on the real rows, orthonormal on the real block | **yes, for frames**: a frame at a zero-padded warm start (the start of every rank-continuation level) would otherwise have a lost tangent direction | `ut3_orthogonal_representations` (all four kinds of SVD in it) |
| (b) the same for truncation, retraction, norm, inner | **no**: the completion carries zero weight; the tensor and the norm are unchanged (checked) | E1 |
| "bitwise" in (b) | no: roundoff-level mass on padded rows would be masked away downstream with roundoff-level effect. Bitwise is how the mechanism happens to deliver it, not something any caller uses — except the chain precondition, which E2 removes | — |
| (c) exact zeros | only to keep the next pad-safe input clean (E2); reported σ are masked downstream anyway | — |
| (d) no tolerance | a design principle, and a good one (no threshold to tune, ranks decided by the masks); no simpler tolerance-free alternative of equal cost found | keep |
| (e) determinism | not for correctness (masks come from ranks, not from `U`); free | keep |
| (f) traced masks | **yes**: the masks ride `scan` `xs` (tt_orth:89; svd:411-412), so inside the body they are traced | keep |

**What a plain masked SVD looks like.** `U, s, Vt = svd(A * row_mask[:, None] * col_mask[None, :])`. It satisfies
(a), the nonzero-σ part of (b) to roundoff, and (c) to roundoff. It fails only (b) at exact-zero σ inside the kept
rank. The cheapest exact fix I can see is what `pad_safe_svd` does (pin the pads with a large σ so they sort out
of the way, using a sketch to keep the cost `O(NM²)` rather than `O(N²M)`): appending `c·diag(¬row_mask)` as extra
columns would also work but costs an `N×(M+N)` SVD, far more for the TT unfoldings (`N = r·n`, `M = r`). The
derivation record (`docs/pad_safe_svd.tex`) lists the other alternatives considered. So: **the algorithm earns its
keep where it is needed; the simplification is to need it in fewer places (E1) and to let it mask its own input
(E2)**, not to replace it.

**`pad_safe_pinned_completion`** (linalg:1003; used by `uniform_padded_frames`, outside this lane) already masks
its own input (by `where`, 1077-1079) and builds its permutations on the host (its masks may not be traced). It is
the model for E2. `pinned_completion` / `pinned_leading_columns` are ragged and not used by this lane.

**Cost** (analytical, for `N ≥ M`, per matrix): plain SVD with `U` about `4NM² + O(M³)` flops in one LAPACK /
cuSOLVER call. `pad_safe_svd`: `A·Ω` (`2NM²`), Householder QR with `Q` formed (`~4NM²`), `QᵀA` (`2NM²`), an `M×2M`
SVD, `Q·W` (`2NM²`), `AᵀU` (`2NM²`), an `M×M` QR, two `argsort`s and four `take_along_axis` gathers — about 3× the
flops and three factorization calls instead of one. On a GPU, batched small factorizations are latency-bound, so the
number of calls matters more than the flops. Not measured (per the maintainer's note on laptop microbenchmarks).

---

## 6. Mask algebra

**The minimal set of facts the code uses.**

1. A mask marks the real slots of one edge; `rank = mask.sum(-1)`. Real entries of every output depend only on
   real entries of the inputs (the contract), provided an operand is masked along every index that is summed over.
2. After an SVD-based orthogonalization or truncation, the content sits in the prefix `[0, rank)`, so output masks
   are `prefix_mask(rank, pad)`, computed on the host from rank recurrences. This is what keeps masks
   loop-invariant at fixed rank (no recompiles).
3. Under `+` masks concatenate; under the weights' Kronecker they Kronecker. No compaction. Gappy masks result.
4. Physical-shape padding is always a prefix, so it is a slice, not a mask.
5. Variation masks = frame masks with the gauge shift (`left[:-1]`, `right[1:]`); a `K` stack repeats them.

**Gappy vs prefix.** Consumers that read a gappy mask: `ut3_to_t3` (boolean index), `ut3frame_to_t3frame` and
`ut3variations_to_t3variations` (`np.argwhere`; same thing, different spelling), the weight converters, and every
orthogonalization (which reads gappy input masks only through `sum` and as `pad_safe_svd` row/column masks —
`pad_safe_svd` accepts interior pads). Producers of prefix masks: every SVD-based function. I found no code that
assumes a prefix where a gappy mask can arrive, and no function that exists only to convert gappy to prefix
(`ut3svd` is the documented canonicalizer, and it is a real operation).

**Functions that exist only to build or reshape masks.**

| Function | Code | What it is | Comment |
|---|---|---|---|
| `ut3_make_masks` (ut3_masking:25) | 3 | two `prefix_mask` calls | 6 library callers; a two-liner (category 3) |
| `ufv_make_frame_masks` (ufv_masking:64) | 5 | four `prefix_mask` calls | 12 library references |
| `ufv_variation_masks` (ufv_masking:27) | 2 | the gauge shift | earns its keep: one home for an off-by-one convention |
| `ufv_variation_masks_over_stack`, `_masks_over_stack` (ufv_masking:195, 209) | 7 | broadcast over `K` | E15 |
| `ufv_frame_widths` (ufv_masking:40) | 1 | `(min(n,N), min(n,N,r²), r, r)` | small, used 5× |
| `ut3_corewise_frame` (ufvc:122) | 3 | doubles the masks | trivial |
| `_tt_left_sweep_pad_masks` (orth:100), `_raw_sweep_step_masks` (svd:284), the `ph` dict (svd:524-561), fvc:197-215 | ~75 | per-step pad-safe masks from rank recurrences | E1 / E7: exist only to feed `pad_safe_svd` per step |
| `_supercore_real_slots` (common:860) | 2 | elementwise boolean masks from the chokepoint | used outside this lane for `mask=` arguments; inside, E4 |
| `readonly_mask_copies`, `ValueHashedMasks`, `require_concrete_masks` (common) | — | jit cache key by value; host masks | earn their keep (recompile avoidance); `require_concrete_masks` is called in ~15 places in this lane, a one-line guard each |

The *invariant-keeping* code that nothing downstream needs is the clean-output-padding set (E2, E3, E6) and the
reported-spectra masks; the mask *forms* themselves are lean.

---

## 7. Before/after sketches

**A. One T3-SVD scan step** (`ut3_svd.py` 197-235 and 238-281, 52 code lines together → about 14), taking E1 and E6:

```python
def _ut3svd_step(Y, x):                       # Y: C+(r, r), the running bond factor
    B, G, frame_mask, tt_mask = x             # one mode
    xnp = get_backend(True, tree_contains_jax((Y, x)))[0]
    C, r, n = Y.shape[:-2], Y.shape[-1], G.shape[-2]
    G = xnp.einsum('...ij,...jak->...iak', Y, G)
    U, s, Vt = xnp.linalg.svd(G.swapaxes(-2, -1).reshape(C + (r * r, n)), full_matrices=False)
    k = n - s.shape[-1]                                        # pad back to width n (fixed scan shapes)
    U, Vt = pad_last(U, k), pad_axis(Vt, -2, k)
    s = pad_last(s, k) * frame_mask                            # the Tucker truncation
    new_B = xnp.einsum('...ij,...jk->...ik', Vt, B)
    M = (U * s[..., None, :]).reshape(C + (r, r, n)).swapaxes(-1, -2).reshape(C + (r * n, r))
    U, s, Vt = xnp.linalg.svd(M, full_matrices=False)
    s = s * tt_mask                                            # the TT truncation
    return s[..., :, None] * Vt, (new_B, U.reshape(C + (r, n, r)), ...)
```

Compiled program: two plain SVDs per mode instead of two pad-safe ones; four fewer elementwise passes.

**B. Real-slot maps of weights** (`_ut3_map_real_weights` 9 lines + `_ufv_map_real_weights` 7 → 3):

```python
def map_real_weights(families, masks, fn):   # UT3Weights (2 families) and UT3FrameWeights (4) alike
    xnp = get_backend(True, tree_contains_jax(families))[0]
    return tuple(fn(xnp, xnp.where(m, w, 1.0)) for w, m in zip(families, masks))   # padding: fn(1), finite
```

**C. `utv_corewise_inner`** (utv:420-446, 10 code lines → 4):

```python
def utv_corewise_inner(a, b, n_stack):
    tkv, ttv = ufv_masking.ufv_apply_variations_masks(a)            # one operand masked: its padding is 0
    keep = lambda x: (0,) + tuple(range(1 + n_stack, x.ndim))        # sum over d and the core axes
    return (tkv * b[0]).sum(axis=keep(tkv)) + (ttv * b[1]).sum(axis=keep(ttv))
```

(Masking both by multiplication is the conservative variant: identical for finite junk.)

**D. `pad_safe_svd` masks its own input; the orthogonalization steps lose `out_mask`**
(`ut3_orthogonalization.py` 125-154: 13 code lines → 6; same for `up_…`, `_tt_left_step_pad_safe`, and the
`outs` stack):

```python
def pad_safe_svd(A, row_mask, col_mask):
    A = A * row_mask[..., :, None] * col_mask[..., None, :]   # junk in, real block out: no caller keeps A clean
    ...                                                       # unchanged

def down_orthogonalize_tucker_supercores(tk, tt, row_mask, col_mask):   # always pad-safe: it builds frames
    xnp = get_backend(True, tree_contains_jax((tk, tt)))[0]
    U, s, Wt = linalg.pad_safe_svd(tk.swapaxes(-2, -1), row_mask, col_mask)
    return U.swapaxes(-1, -2), xnp.einsum('...aib,...x,...xi->...axb', tt, s, Wt)
```

**E. `utv_corewise_retract`** (utv:380-417, 17 code lines → 10): the last statement becomes
`return (bcast_sc(down_sc) + dB, bcast_sc(G_sc) + dG, shape, masks)`; `utv_to_ut3` loses its last two
statements the same way.

---

## 8. Per-module function tables

Columns: name, line, code lines, ragged twin, "ragged body again" (could the ragged function run on the padded
arrays as is, per `uniform_polymorphism.md`), callers (library refs outside the defining file / test files /
example+doc files), tentative recommendation. Library counts are `grep -w` references and include docstring
mentions; treat them as upper bounds.

### `ut3_masking.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `ut3_make_masks` | 25 | 3 | — | — | 6 / 2 / 2 | keep (or inline `prefix_mask`) |
| `ut3_apply_masks` | 52 | 15 | — | — | 33 / 5 / 1 | keep (the mechanism) |

### `ufv_masking.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `ufv_variation_masks` | 27 | 2 | — | — | 9 / 3 / 4 | keep |
| `ufv_frame_widths` | 40 | 1 | — | — | 3 / 3 / 3 | keep |
| `ufv_make_frame_masks` | 64 | 5 | — | — | 12 / 1 / 2 | keep |
| `ufv_apply_frame_masks` | 89 | 27 | — | — | 21 / 5 / 5 | keep |
| `ufv_apply_variations_masks` | 146 | 19 | — | — | 24 / 7 / 0 | keep |
| `ufv_variation_masks_over_stack`, `_masks_over_stack` | 195, 209 | 1, 6 | — | — | 4 / 2 / 0 | merge with the other `K`-broadcasts (E15) |

### `ut3_constructors.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `_broadcast_ranks`, `_ut3_constant` | 42, 65 | 10, 23 | `t3_constructors` | no (masks) | internal | drop the output mask (E3) |
| `ut3_zeros`, `ut3_ones`, `ut3_corewise_randn` | 110-133 | 4, 1, 1 | `t3_*` | no | 1 / 1 / 2-15 | keep |
| `ut3_save`, `ut3_load` | 148, 167 | 6, 8 | — | — | 2 / 0 / 2-3 | keep |

### `ut3_conversions.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `t3_to_ut3` | 31 | 26 | — | — | 4 / 6 / 24 | keep |
| `ut3_to_dense` | 88 | 5 | `t3_to_dense` | yes: calls the shared `t3_to_dense_chain` | 2 / 6 / 41 | keep (model of polymorphism done right) |
| `ut3_to_t3` | 127 | 25 | — | — | 2 / 2 / 15 | keep; it shows the simple unstack pattern E9 proposes |
| `t3weights_to_ut3weights`, `ut3weights_to_t3weights` | 180, 238 | 21, 15 | — | — | 1-2 / 1 / 2-3 | keep |

### `ut3_operations.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `ut3_leaf_structure`, `_first_data_leaf`, `tree_depth_of_tree_over_leaf` | 54, 64, 187 | 1, 3, 1 | — | — | internal + frontend | E9 |
| `ut3_squash_tails` | 72 | 11 | `t3_squash_tails` | yes (`tt_squash_tails` + mask update) | 5 / 2 / 15 | keep; mask only the boundary bonds |
| `ut3_pad_ranks` | 94 | 13 | — | — | 3 / 0 / 4 | keep |
| `ut3_reverse` | 118 | 2 | `tt_reverse` | yes | 3 / 0 / 3 | keep |
| `ut3_unstack`, `ut3_stack` | 124, 151 | 9, 12 | `t3_unstack`, `t3_stack` | no | 2-3 / 0 / 2-3 | E9 |
| `ut3_absorb_weights` | 194 | 8 | `t3_absorb_weights` | no (d-vectorized) | 10 / 2 / 7 | keep (already garbage-transparent) |
| `ut3_weights_consistent` | 238 | 12 | `t3_weights_consistent` | no | 4 / 0 / 4 | keep (structural check) |
| `_ut3_map_real_weights`, `ut3_reciprocal_weights`, `ut3_sqrt_weights` | 271-317 | 9, 1, 1 | — | — | 1-4 / 0-1 / 1-2 | E5, E10 |
| `_weight_pair_backend`, `ut3_concatenate_weights`, `ut3_kronecker_weights` | 326-360 | 3, 5, 8 | `t3_concatenate_weights`, `t3_kronecker_weights` | the per-edge op is the same | 1-3 / 0 / 2-3 | E10 |

### `ut3_linalg.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `ut3_scale` | 51 | 5 | `t3_scale` | nearly | 2 / 0 / 4 | keep |
| `ut3_add` | 61 | 18 | `t3_add` | no (vectorized block) | 3 / 1 / 9 | keep |
| `ut3_sum_stack` | 95 | 19 | `t3_sum_stack` | no | 1 / 0 / 2 | keep |
| `ut3_inner_product` (+ step) | 138, 126 | 14, 4 | `t3_inner_product` | close: mask, squash, absorb, zipper | internal / 1 / 0 | keep; E14 |
| `ut3_norm_orthogonalized` | 163 | 7 | `t3_norm` fast path | — | internal | E14 |
| `_ut3_left_orthogonalized`, `_norm_sq_value`, `_inner_value` | 179-214 | 2, 2, 1 | — | — | internal | forwarders; E1 makes the SVDs plain |
| `_norm_sq_jax`, `_inner_jax` (custom_jvp) | 218, 234 | 11, 12 | — | — | internal | keep (see §9) |
| `ut3_norm`, `ut3_inner` | 251, 269 | 7, 5 | `t3_norm`, `t3_inner_product` | — | 2-3 / 1-2 / 6-9 | keep |
| `ut3_weighted_norm`, `ut3_weighted_inner` | 283, 306 | 2, 3 | `t3_weighted_*` | yes (absorb + norm) | 4-5 / 2 / 3-7 | keep |
| `_masked_core_pair`, `_masked_directions` | 330, 336 | 1, 1 | — | — | internal | keep |
| `ut3_inner_product_corewise_transpose` | 343 | 5 | `t3_…` | yes: masks then calls the ragged kernel | 0 / 2 / 0 | E3, E14 |
| `ut3_precompute_inner_product_sweep` | 361 | 1 | `t3_…` | yes | 3 / 2 / 0 | keep |
| `ut3_inner_product_corewise_hessian_from_sweep` | 372 | 3 | `t3_…` | yes | 4 / 1 / 1 | keep; output mask by ruling (E3) |
| `ut3_inner_product_corewise_hessian` | 426 | 2 | `t3_…` | yes | 0 / 2 / 0 | E14 |

### `ut3_orthogonalization.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `ut3_orthogonality_residual` | 35 | 19 | `t3_orthogonality_residual` | no (masked Gram) | 3 / 0 / 4 | keep |
| `_left/_right_orthogonalized_tt_ranks` | 81, 90 | 6, 7 | `ranks.py` recurrences | — | internal | E7 |
| `_tt_left_sweep_pad_masks` | 100 | 12 | — | — | 8 (ut3_svd, fv_conversions) | shrinks to rows/cols with E2 |
| `down_orthogonalize_tucker_supercores` | 125 | 13 | `t3_down_orthogonalize_tucker_cores` | the plain branch is | 6 | E1, E2 |
| `up_orthogonalize_tt_supercores` | 182 | 17 | `t3_up_orthogonalize_tt_cores` | the plain branch is | 2 | E1, E2 |
| `ut3_down/_up/_left/_right_orthogonalize_*` | 157-248 | 15, 13, 8, 10 | `t3_*` | via polymorphic `tt_left_orthogonalize` | 1-2 / 0-1 / 2 | keep; pad-safe by E1's ruling |

### `ut3_svd.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `_cap_ranks` | 34 | 5 | `normalize_max_ranks` use | — | internal | keep |
| `ut3svd` | 47 | 37 | `t3svd` | no (masks, shrink) | 10 / 3 / 19 | keep |
| `ut3_rank_adjustment_sweep`, `_reduce_left_to_right` | 129, 158 | 7, 26 | `t3_rank_adjustment_sweep` | no | 2 / 0 / 5 | `_reduce_left_to_right` repeats `ut3svd`'s skeleton with minimal ranks as caps; possibly `ut3svd(…, caps=minimal, assume_orthogonal=True)` (not verified that raw-sweep ranks equal minimal ranks then) |
| `_ut3svd_step` / `_ut3svd_step_pad_safe` | 197, 238 | 26, 26 | `t3_down_svd_tt_core` + `t3_left_svd_tt_core` | no: scan with fixed shapes and mask truncation | internal | one body (E1/E8, sketch A) |
| `_raw_sweep_step_masks` | 284 | 24 | `compute_raw_sweep_ranks` | duplicate recurrence | internal | E1/E7 |
| `ut3svd_supercores` | 321 | 55 | — | — | internal / 1 / 1 | E1/E8 |
| `_ut3svd_shared_step` / `_pad_safe` | 421, 449 | 15, 15 | phase 1 of `_t3svd_shared` | no | internal | one body |
| `_ut3svd_shared_supercores` | 478 | 137 | `_t3svd_shared` (57) | the four phases mirror it | internal | E1/E7: ~60 lines go |

### `utv_operations.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `_tangent_stack_split`, `_pair_leaves`, `_unpair_leaves`, `_depth_to_pair` | 58-92 | 3, 3, 4, 4 | `tv_operations` twins | same idea | internal | E9 |
| `utv_unstack/stack_tangent_stack`, `utv_unstack/stack_frame_stack` | 103-143 | 2, 1, 5, 6 | `tv_*` | — | 1-2 / 0 / 2-4 | E9 |
| `utv_sum_tangent_stack` | 160 | 12 | — | — | 1 / 0 / 2 | E12 |
| `utv_to_ut3` | 188 | 89 | `tv_to_t3` | no (vectorized blocks) | 3 / 4 / 22 | keep; drop output mask (E3) |
| `utv_retract` | 333 | 17 | `tv_retract` | — | 5 / 4 / 7 | keep; faster with E1 |
| `utv_corewise_retract` | 380 | 17 | corewise add | — | 2 / 0 / 4 | drop output mask (sketch E) |
| `utv_corewise_inner` | 420 | 10 | `corewise` inner | — | 3 / 2 / 14 | sketch C |
| `utv_orthogonal_gauge_projection` | 449 | 12 | `tv_…` | d-vectorized twin | 5 / 3 / 10 | keep; mask the frame only |
| `utv_oblique_gauge_projection` (+ step) | 500, 486 | 12, 6 | `tv_…` | d-vectorized + scan | 2 / 1 / 6 | keep; mask the frame only |
| `utv_gauge_residual` | 537 | 16 | `tv_gauge_residual` | — | 2 / 3 / 14 | keep |
| `utv_project_ut3_onto_tangent_space` | 580 | 17 | `tv_project_t3_onto_tangent_space` | uses polymorphic zippers | 4 / 8 / 6 | keep; E16 |
| `_check_uniform_lift_factors`, `_tie_group_slices`, `_group_sum` | 626-666 | 12, 8, 4 | — | — | internal | keep |
| `utv_corewise_lift`, `utv_corewise_lift_transpose` | 673, 734 | 11, 11 | `tv_corewise_lift(_transpose)` | contract strings | 5 / 2 / 0; 2 / 2 / 0 | drop entry and exit masks (E16) |
| `ufv_weighted_norm`, `ufv_weighted_inner` | 760, 791 | 3, 3 | `fv_weighted_*` | yes | 2-3 / 0-1 / 3 | keep (placed here for imports, as its docstring says) |

### `ufv_operations.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `ufv_variation_shapes` | 72 | 5 | `fv_variation_shapes` | — | 3 / 2 / 3 | keep |
| `ufv_leaf_structure`, `_first_data_leaf`, `ufv_unstack_axes`, `ufv_stack_axes`, `ufv_unstack`, `ufv_stack` | 99-189 | 1, 3, 9, 11, 2, 1 | — | — | 3-5 / 0-1 / 0 | E9 |
| `ufv_variations_sum_stack` | 198 | 15 | — | — | 1 / 0 / 0 | E12 |
| `ufv_frame_reverse`, `ufv_variations_reverse` | 228, 245 | 10, 7 | `fv_frame_reverse` | — | 1 / 0 / 2-3 | keep |
| `ufv_save`, `ufv_load` | 258, 266 | 2, 6 | — | — | 2 / 0 / 2-3 | keep |
| `ufv_frame_orthogonality_residual` | 278 | 16 | `fv_frame_orthogonality_residual` | no | 2 / 2 / 10 | keep |
| `_zero_the_padding`, `_masked_frame_as_ragged` | 307, 319 | 3, 3 | — | — | internal | E4 (`_masked_frame_as_ragged` is a good idea: reuse the ragged residual on masked slices) |
| `ufv_frame_consistency_residual`, `ufv_centers_consistency_residual` | 338, 379 | 1, 14 | `fv_*` | yes, on masked slices | 3, 2 / 4, 5 / 0 | keep |
| `ufv_zero_point_frame` | 439 | 16 | `fv_zero_point_frame` | yes, by round trip | 3 / 2 / 1 | keep (host, once per run) |
| `_real_rcond`, `_real_values`, `_real_group_levels` | 494-627 | 2, 2, 5 | — | — | internal | E11 |
| `ufv_lift_factors`, `ufv_tied_lift_factors` | 517, 647 | 35, 8 | `fv_lift_factors`, `fv_tied_lift_factors` | same derivation, d-prefixed | 11, 10 / 3, 2 / 0-1 | keep; E11 |
| `ufv_absorb_weights`, `ufv_weights_consistent`, `ufv_weights_from_ut3_weights` | 719-796 | 6, 20, 5 | `fv_*` | — | 9, 2, 1 / 0 / 2-6 | keep |
| `_ufv_map_real_weights`, `ufv_reciprocal/sqrt/concatenate/kronecker_weights` | 817-865 | 7, 1, 1, 5, 8 | `fv_*` | — | 1 each | E5, E10 |

### `ufv_conversions.py`

| name | line | code | twin | same body? | callers | rec. |
|---|---|---|---|---|---|---|
| `_pad_stack`, `_broadcast_ranks_over_stack` | 32, 50 | 7, 2 | — | — | internal | keep |
| `ut3_orthogonal_representations` | 60 | 12 | `t3_orthogonal_representations` | calls it (E13) | 31 / 17 / 23 | keep |
| `ut3_corewise_frame` | 122 | 3 | `t3_corewise_frame` | — | 2 / 2 / 3 | keep |
| `ut3frame_to_t3frame`, `t3frame_to_ut3frame`, `ut3variations_to_t3variations`, `t3variations_to_ut3variations` | 141-308 | 29, 28, 24, 25 | — | — | 2-6 / 2-6 / 2-4 | keep; the `argwhere` vs boolean-index spelling differs from `ut3_to_t3` (cosmetic) |
| `t3frameweights_to_ut3frameweights`, `ut3frameweights_to_t3frameweights` | 362, 407 | 12, 11 | — | — | 1 / 0-1 / 2 | keep |

Shape validation in this lane is light (the `valid` column sums to about 40 lines across the 11 modules); a few
structural guards with real content (`ut3_weights_consistent`, `ufv_weights_consistent`: mask equality that
padding would otherwise hide).

---

## 9. What is right and should stay

* **The multiply chokepoints** (`ut3_apply_masks`, `ufv_apply_*_masks`). One mechanism, cheap, jit-friendly. The
  simplification is in *where* they are called, not in them.
* **Prefix masks from host rank recurrences, after SVD-based orthogonalization.** Masks come out the same at every
  step at fixed rank, so nothing recompiles. `prefix_mask` is a one-line primitive used everywhere.
* **`pad_safe_svd` for frames.** Checked: at a zero-padded warm start a plain SVD leaves the frame's real block
  non-orthonormal (deviation 1.0), i.e. a lost tangent direction at the start of every rank-continuation level. Its
  traced-mask support is needed because the masks ride `scan` `xs`. Not replaceable by anything simpler of equal
  cost that I found.
* **Truncation by masking the singular values, inside a scan with fixed padded shapes** (pad back to width, then
  multiply). This is the essential uniform idea; it is what makes the uniform T3-SVD `jit`-able over a stack of
  varying ranks.
* **Garbage-transparent weight ops** (`ut3_absorb_weights`, `ufv_absorb_weights`, concatenate, Kronecker: no
  masking). They already follow 2ii; their docstrings argue it well.
* **Masks concatenate under `+` and Kronecker under weights' `⊙`, with no compaction.** Minimal and correct.
* **Shared polymorphic kernels where the body really is the same**: `ut3_to_dense` → `t3_to_dense_chain`,
  `ut3_left_orthogonalize_tt_cores` → `tt_left_orthogonalize`, `ut3_precompute_inner_product_sweep` →
  `t3_linalg`, the consistency residuals → `fv_*` on masked slices (`_masked_frame_as_ragged`),
  `ufv_zero_point_frame` → ragged by round trip.
* **The custom JVP for `ut3_norm` / `ut3_inner`** (lin:195-248). A padded train has repeated exact-zero singular
  values, so differentiating through the SVD gives `nan`; the rule (value from the stable orthogonalized path,
  derivative from the plain zipper against the orthogonalized other side) is the right fix and ~25 lines.
* **The weight consistency predicates** (mask equality): a real structural check that padding would otherwise
  hide.

## 10. Themes (principles that settle many cases)

1. **Mask where you sum, nowhere else.** For real-entry correctness an operand must be masked along each index
   that is contracted or reduced over, and an SVD's input must be masked. Masking outputs, non-contracted axes, or
   already-masked data only cleans padding. About 20 sites in this lane are of the second kind (§4).
2. **The function that needs zero padding makes it.** `pad_safe_svd`'s precondition grew a clean-chain invariant
   that four callers maintain (`out_mask`). Masking inside it removes the invariant. `pad_safe_pinned_completion`
   already does this.
3. **Pad-safety belongs to frames.** The completion at a zero singular value matters only when the result is used
   as an orthonormal basis. Truncation, retraction, norm and inner product need only the tensor, and are cheaper
   and simpler with a plain SVD. This one ruling removes the twin code paths in `ut3_svd`.
4. **`where` versus multiply differs only for `nan`/`inf`.** With finite junk the caller's responsibility, every
   select-mask helper reduces to a multiply, and every double `where` to a single one.
5. **Mask the once-per-frame object, not the per-iteration one.** Factors built once per frame (lift factors) can
   carry clean padding so that the per-CG-iteration contractions need no mask at all.
6. **One recurrence, one home.** The rank recurrences that define the output masks also define the per-step masks;
   they are written twice today.

## 11. Not determined

* Whether any consumer outside this lane relies on clean *output* padding of frames, gradients or retracted points
  (frontends, `geometry.py`, users running optax on raw supercores). Settling it: remove the output masks (E2, E3)
  on a branch and run the uniform tests; read `geometry.py`'s and the sampling engine's entry masking.
* Whether `ut3_rank_adjustment_sweep` stays lossless on a plain-SVD `ut3svd` result in general (one example passed),
  and whether the frontend's `left_orthogonalize()` users expect orthonormal real blocks at rank-deficient points
  (E1's question).
* The speed of `pad_safe_svd` against a plain SVD on GPU at realistic sizes: analytical estimate only (~3× flops,
  three factorization calls vs one).
* Whether `_reduce_left_to_right` equals `ut3svd` with minimal-rank caps and `assume_orthogonal=True` (would make
  it a three-line wrapper).
* Whether replacing the real-dimension clip by the padded-dimension one (E11) moves any test past its tolerance.
* The share of the ~40 test sites asserting exact-zero padding that belong to this lane's functions (I counted by
  grep, not by reading each).
