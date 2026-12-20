# R7: does the uniform algebra read as the mathematics?

Files: `t3toolbox/backend/algebra/{ut3_svd, ut3_linalg, ut3_orthogonalization, ut3_operations, ut3_conversions,
ut3_constructors, ut3_masking, utv_operations, ufv_operations, ufv_conversions, ufv_masking}.py`, `pad_safe_svd` and the
pinned completions in `backend/base/linalg.py`, and the shared pieces the lane runs through
(`tt_orthogonalization.py`, the uniform branch of `fv_conversions.t3_orthogonal_representations`, `_supercore_real_slots` /
`_select_real_slots` in `base/common.py`). Paths below are relative to `t3toolbox/backend/`.

Checks run (scripts in `/tmp/claude-1000/s/525195514197/scratchpad/survey2/r7/`, a few seconds each):

| Script | What it shows |
|---|---|
| `outmask_check.py`, `outmask_check2.py` | With every `out_mask` removed, no `pad_safe_svd` input ever has nonzero padding, and `ut3svd` and `ut3_orthogonal_representations` give identical real blocks (unshared d=4 and shared d=3, both at degenerate points). Only the frames' *padding* changes (pad coordinate vectors, entries up to 1.0). |
| `sketch_ut3svd.py`, `sketch_test.py`, `sketch_jit.py` | The rewrite sketch of §3.1 reproduces `ut3svd` exactly (same masks, dense difference 0.0, spectra difference 0.0 on real slots, left-orthogonality residual 1e-15) on six cases: degenerate point with and without caps, full rank with unsquashed tails and per-edge caps, a stack of two with different ranks, per-element caps, `assume_orthogonal=True`; and under `jax.jit` (difference 0.0). |
| `tails_check.py`, `tails_lift.py` | **Two wrong answers** on a frame whose last bond has more than one real slot (unsquashed tails, `r_d = 3`): `utv_to_ut3(include_shift=True)` differs from the ragged `tv_to_t3` by 26 on a tensor of size 65; `utv_corewise_lift` differs from `tv_corewise_lift` by 1.85 on the last TT core's real block. `include_shift=False` and the other cores agree to 1e-16. See §6, D1 and D2. |
| `jvp_check.py` | `jax.grad` of the ragged `t3_norm` is finite at a degenerate point; the uniform `ut3_norm` (custom JVP) is finite too. |

---

## 1. Operations

"Openings" are other library functions a reader opens from the entry point, leaving out `contract`, `get_backend`,
`prefix_mask`, numpy. "Reached / private / depth" are from `entry_fragmentation.csv` (they include vocabulary, so they
overcount slightly); the ragged twin's figures are given for comparison where they exist.

| Operation | Mathematics | Entry point | Reached / private / depth (ragged twin) | Verdict |
|---|---|---|---|---|
| T3-SVD, unshared | Squash tails; down-orthogonalize the Tucker cores, right-orthogonalize the TT chain; for `i = 0..d-1`: truncated SVD of `G_i`'s up-matricization (push `Vᵀ` into `B_i`), truncated SVD of `G_i`'s left unfolding (push `s Vᵀ` into `G_{i+1}`). | `ut3_svd.ut3svd` :47 → `ut3svd_supercores` :321 | 23 / 10 / 4 (`t3svd`: 22 / 8 / 5) | **Hard to follow.** Not for its openings, which match ragged, but because the file holds every step twice (plain and pad-safe), the sweep is selected by `content=None`, and the rank recurrence is evaluated twice (stepwise for masks, whole for output masks). §3.1. |
| T3-SVD, grouped (SF-T3) | TT-bond rounding sweep; one lossless right sweep collecting every center `H_i`; one truncated SVD of each group's concatenated up-matricizations; lossless left sweep. | `ut3_svd._ut3svd_shared_supercores` :478 (137 code lines) | (`_t3svd_shared`: 57 code lines) | **Hard to follow.** Every one of the five phases is `if ph is None: plain else: pad-safe`, and a 37-line host block (524-561) re-derives the four phase recurrences that `ranks.compute_raw_sweep_ranks` also holds. §3.2. |
| Rank-adjustment sweep | The T3-SVD sweep with no caps, on an oppositely-orthogonal input: drops structurally redundant rank. | `ut3_svd.ut3_rank_adjustment_sweep` :129 → `_reduce_left_to_right` :158 | 24 / 10 / 5 | Followable with effort: a good idea (the capped sweep with caps = minimal ranks), but it inherits §3.1's twins; the reader must know that minimal-rank caps make the capped sweep lossless here. |
| Core-local orthogonalizations (down, up, left, right) | One SVD per core (down, up), or one left/right SVD sweep, remainder pushed to the neighbour. | `ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores` :157, `ut3_up_…` :214, `ut3_left_…` :235, `ut3_right_…` :248 | 5 / 1–2 / 2–3 | **Reads as the mathematics.** Entry mask, host rank, one pad-safe call, output masks, in that order. Blemishes: `out_mask` (§3.3), `[::-1]` on three mask arrays for the right sweep (256-258), unused `xnp` (237-238, 250-251). |
| Orthogonal representations (frame + centers) | Down-orthogonalize; left sweep (L); right sweep from L (R and the TT centers H); up SVD of H (U and the Tucker centers V). | `ufv_conversions.ut3_orthogonal_representations` :60 → `fv_conversions.t3_orthogonal_representations` :123 | 18 / 6 / 4 | Followable with effort. The four steps of the ragged function are each split by `if uniform_masks is None` (fvc 217-263), and 25 lines of uniform-only recurrences (197-215) sit between the setup and the steps. `ufv_conversions` then recomputes the same four recurrences in `ranks.compute_orthogonal_representation_ranks` (ufvc 111). |
| Norm and inner product | `‖x‖ = ‖last core‖` after left-orthogonalization; derivative `d‖x‖² = 2⟨x, dx⟩` with the orthogonalized `x` held fixed. | `ut3_linalg.ut3_norm` :251, `ut3_inner` :269 | 23 / 12 / 8 (`t3_norm`: 4 / 0 / 3) | Followable with effort. The value is recognisable; the depth comes from the custom JVP (six helpers: `_norm_sq_value`, `_inner_value`, `_norm_sq_jax`, `_inner_jax` and their nested `f`, `f_jvp`). The comment block 195-208 states the rule well. The same data is masked three times on the value path (orth:163, orth:240, lin:171). Stale docstring at 183-189 (says `ut3_norm` does not exist). |
| Inner product (zipper) | `⟨x, y⟩` by the left-to-right zipper of the two trains. | `ut3_linalg.ut3_inner_product` :138 | 8 / 4 / 3 | **Reads as the mathematics.** Mask both, squash, absorb Tucker into TT, scan the zipper step. |
| Tangent → doubled-rank T3 (and `+ base point`) | `[D; V]` Tucker cores; block-bidiagonal TT cores `[[R, 0], [H, L]]` (eqs. 49-52). | `utv_operations.utv_to_ut3` :188 (143 lines) | 11 / 8 / 3 (`tv_to_t3`: 5 / 2 / 3) | Followable with effort. The main body (259-330) matches `tv_to_t3` block for block, through three nested core builders. A 33-line tied-sharing prelude (225-257) comes first. **Wrong with tails when `include_shift=True`** (D1). |
| Retraction | Embed `base + v`, T3-SVD back to the base point's ranks. | `utv_retract` :333 | 38 / 19 / 5 (`tv_retract`: 29 / 10 / 6) | **Reads as the mathematics** in its own body (embed, broadcast the frame ranks over `K`, `ut3svd`, pad back to the frame's widths); its depth is §3.1's. |
| Gauge projections | Orthogonal: `V ← V − (V Dᵀ) D`, `H ← H − L (Lᵀ H)` except the last core. Oblique: the same, compensating through `U` and through `R` with a left-to-right carry. | `utv_orthogonal_gauge_projection` :449, `utv_oblique_gauge_projection` :500 | 9 / 2 / 4; 3 / 0 / 2 | **Reads as the mathematics** (models, §5). |
| Projection onto the tangent space | Change `x` to the frame's down basis, zip left and right environments, contract to `(V, H)`, gauge. | `utv_project_ut3_onto_tangent_space` :580 | 18 / 4 / 5 | **Reads as the mathematics.** |
| Exact-Hessian lift and its transpose | `Ḃ_i = (S_iᵀ)^{+ε} V_i`, `Ġ_i = H_i ×₃ T_i^{+ε}`, `Ġ_{d-1} = H_{d-1}`. | `utv_corewise_lift` :673, `_transpose` :734 | 10 / 6 / 3; 13 / 7 / 3 | Reads as the mathematics: two `contract` lines (724, 728). Extras: a structural guard, the tied slices, entry and exit masks. **Wrong with tails** in the last slot (D2). |
| Lift factors | Zip L against R to get `T_i`, centers `H_i = L_i T_i`, `S_iᵀ = ⟨U_i, H_i⟩`, damped pseudo-inverses. | `ufv_operations.ufv_lift_factors` :517 | 9 / 2 / 2 | Followable. Recognisable derivation (595-602); then 15 lines of real-dimension clips and re-masks (605-622) that exist to match ragged's clip value and to clean padding. |
| Conversions ragged ↔ uniform | Pad each core and stack; select real slots through the masks. | `ut3_conversions.t3_to_ut3` :31, `ut3_to_t3` :127, `ufv_conversions.t3frame_to_ut3frame` :197, `ut3frame_to_t3frame` :141 | ≤10 / ≤4 / ≤3 | **Read as the mathematics.** Same selection spelled two ways (boolean index in `ut3_to_t3`, `np.argwhere` in `ut3frame_to_t3frame`); padding spelled three ways (`_pad_stack`, the nested `pad_to`, `tucker/tt_change_core_shapes`). |
| Pad-safe SVD | §3.3. | `base/linalg.pad_safe_svd` :566 | 1 / 1 / 1 | Followable with the design record (`docs/pad_safe_svd.tex`). |

---

## 2. Helpers

Class key (brief, test 3): **M** mathematical sub-step, **F** fragment, **P** plumbing, **V** validation, **D** duplicate,
**X** dead. "Name" is test 4: does the name say what it is to a mathematician?

### `ut3_svd.py`

| Name | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_cap_ranks` | 34 | 11 | 1 | `min(rank, max-rank spec)` on the host | P | yes |
| `_reduce_left_to_right` | 158 | 37 | 1 | the minimal-rank sweep, one direction | M | partly: "reduce" here, "rank adjustment" in the public name |
| `_ut3svd_step` | 197 | 39 | scan (plain path only) | one mode of the sweep, plain SVDs | D of the next | yes |
| `_ut3svd_step_pad_safe` | 238 | 44 | scan | one mode of the sweep, pad-safe SVDs | M | yes |
| `_raw_sweep_step_masks` | 284 | 35 | 1 | the raw-sweep rank recurrence evaluated step by step → per-step SVD masks | P, and D of `ranks.compute_raw_sweep_ranks` | partly ("raw sweep" is a coined term) |
| `_ut3svd_shared_step` | 421 | 26 | scan (plain path only) | one TT-bond rounding step, plain | D of the next | yes |
| `_ut3svd_shared_step_pad_safe` | 449 | 27 | scan | one TT-bond rounding step, pad-safe | M | yes |
| `_ut3svd_shared_supercores` | 478 | 193 | 2 | the grouped T3-SVD (Algorithm 1) | M (with two computations interleaved) | yes |

### `ut3_linalg.py` (12)

| Name | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_ut3_inner_product_step` | 126 | 10 | scan | one zipper step | M | yes |
| `_ut3_left_orthogonalized` | 179 | 14 | 6 | down- then left-orthogonalize | M | yes |
| `_norm_sq_value` | 209 | 3 | 4 | `‖·‖²` of the left-orthogonalized train | F | yes |
| `_inner_value` | 214 | 2 | 3 | `⟨·,·⟩` of the two left-orthogonalized trains | F | yes |
| `_norm_sq_jax` | 218 | 14 | 1 | wraps the value in `jax.custom_jvp`, closing over shape and masks | P | role ("_jax") |
| `_norm_sq_jax.f` | 221 | 2 | 1 | the primal | P | role (jax convention) |
| `_norm_sq_jax.f_jvp` | 225 | 6 | 1 | the rule `2⟨x, dx⟩` | M | role (jax convention) |
| `_inner_jax` | 234 | 15 | 1 | as `_norm_sq_jax`, for `⟨x, y⟩` | P | role |
| `_inner_jax.f` | 236 | 2 | 1 | the primal | P | role |
| `_inner_jax.f_jvp` | 240 | 8 | 1 | the rule `⟨dx, y⟩ + ⟨x, dy⟩` | M | role |
| `_masked_core_pair` | 330 | 4 | 3 | `tuple(ut3_apply_masks(data))` | D of `ut3_apply_masks` | yes |
| `_masked_directions` | 336 | 5 | 1 | mask directions with the point's masks | P | yes |

### `ut3_orthogonalization.py`, and the two steps in `tt_orthogonalization.py` it runs

| Name | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_left_orthogonalized_tt_ranks` | 81 | 7 | 1 | `r_{i+1} ← min(r_i n_i, r_{i+1})` | M (rank recurrence), one of ~7 copies (§4) | yes |
| `_right_orthogonalized_tt_ranks` | 90 | 8 | 1 | `r_i ← min(n_i r_{i+1}, r_i)` | M, same | yes |
| `_tt_left_sweep_pad_masks` | 100 | 23 | 5 | per-step (rows, cols, outs) masks for a left TT sweep; reversed inputs for a right sweep | P | partly ("pad masks" = real slots of each step's SVD input) |
| `tt_orthogonalization._tt_left_step` | 25 | 9 | scan | one left-SVD step, plain | M (the ragged step) | yes |
| `tt_orthogonalization._tt_left_step_pad_safe` | 36 | 20 | scan | the same step, pad-safe, plus `out_mask` | M | yes |

### `ut3_operations.py`, `ut3_conversions.py`, `ut3_constructors.py`

| Name | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `ut3_operations._first_data_leaf` | 64 | 6 | 1 | drill a tree to its first `.data` leaf | P, D of `ufv_operations._first_data_leaf` | role |
| `ut3_operations._ut3_map_real_weights` | 271 | 26 | 2 | apply `fn` to the real slots, padding → 1 before and → 0 after | P, D of `_ufv_map_real_weights` | yes |
| `…_map_real_weights.go` | 290 | 3 | 1 | the double `where` | F | role |
| `ut3_operations._weight_pair_backend` | 326 | 5 | 2 | unpack two weights, check masks host | P | role |
| `ut3_kronecker_weights.kron_last` | 394 | 3 | 1 | last-axis Kronecker product | M, D of `ufv_kronecker_weights.kron_last` | yes |
| `t3weights_to_ut3weights.pad_to` | 223 | 6 | 1 | pad and stack | P, D of `ufv_conversions._pad_stack` | role |
| `ut3_constructors._broadcast_ranks` | 42 | 21 | 1 | rank spec → `(L,)+stack` int array | P | yes |
| `ut3_constructors._ut3_constant` | 65 | 43 | 3 | zeros/ones/randn supercores, masked | P | role |

### `utv_operations.py` (16: 8 private, 8 nested)

| Name | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_tangent_stack_split` | 58 | 13 | 2 | `(|K|, |C|)` from the two `.data` | P | yes |
| `_pair_leaves` | 73 | 8 | 1 | zip a frame tree and a variations tree to a fixed depth | P | role |
| `_unpair_leaves` | 83 | 7 | 1 | inverse | P | role |
| `_depth_to_pair` | 92 | 9 | 1 | count tree depth without entering `shape` | P | role |
| `utv_to_ut3.bcast` | 266 | 3 | 1 | frame supercore `(d,)+C+…` → `(d,)+K+C+…` | P | role |
| `utv_to_ut3.first_core` | 277 | 5 | 1 | the first block core | M | yes |
| `utv_to_ut3.mid_cores` | 283 | 11 | 1 | the block-bidiagonal middle cores | M | yes |
| `utv_to_ut3.last_core` | 295 | 10 | 1 | the last block core (+ base point) | M | yes |
| `utv_retract.bcast_over_K` | 365 | 3 | 1 | frame ranks over `K` | P | yes |
| `utv_corewise_retract.bcast_sc` | 407 | 2 | 1 | insert `K` axes after `d` | P | role |
| `utv_corewise_retract.bcast_mask` | 410 | 3 | 1 | masks over `K` | P, D of `ufv_masking._masks_over_stack` | role |
| `utv_corewise_inner.masked` | 439 | 3 | 1 | variations masked by `where` | P, D of `ufv_apply_variations_masks` | role |
| `_utv_oblique_gauge_step` | 486 | 12 | scan | one core of the oblique gauge sweep | M | yes |
| `_check_uniform_lift_factors` | 626 | 21 | 2 | lift factors have the uniform layout | V | yes |
| `_tie_group_slices` | 649 | 15 | 2 | write each group's block into its modes' slices | P | yes |
| `_group_sum` | 666 | 5 | 1 | `Tᵀ`: sum of a group's slices | M | yes |

### `ufv_operations.py` (10), `ufv_conversions.py`, `ufv_masking.py`

| Name | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `ufv_operations._first_data_leaf` | 112 | 6 | 2 | as in `ut3_operations` | D | role |
| `ufv_frame_orthogonality_residual.dev` | 294 | 2 | 1 | `max |Gram − diag(mask)|` | M | short |
| `_zero_the_padding` | 307 | 10 | 2 | supercores with padding set to 0 by `where` | P, D of `common._select_real_slots` | yes, but a third name for the same act |
| `_masked_frame_as_ragged` | 319 | 17 | 2 | masked supercores as tuples of zero-padded cores | P | yes |
| `_real_rcond` | 494 | 10 | 1 | `eps · max(m, n)` at the real sizes | P (exists to reproduce ragged's clip exactly) | yes |
| `_real_values` | 506 | 9 | 1 | which reported singular values are real | P (cleans reported values) | yes |
| `_real_group_levels` | 627 | 18 | 2 | real levels and clip size of a group spectrum | P | yes |
| `_ufv_map_real_weights` | 817 | 17 | 2 | as `_ut3_map_real_weights`, four families | D | yes |
| `_ufv_map_real_weights.go` | 829 | 3 | 1 | double `where` | D | role |
| `ufv_kronecker_weights.kron_last` | 878 | 3 | 1 | last-axis Kronecker | D | yes |
| `ufv_conversions._pad_stack` | 32 | 16 | 3 | pad each core, stack | P | yes |
| `ufv_conversions._broadcast_ranks_over_stack` | 50 | 8 | 3 | ranks per edge → `(L,)+C` | P, near-D of `_broadcast_ranks` | yes |
| `ufv_masking._masks_over_stack` | 209 | 17 | 3 | masks over `K` | P | yes |
| `_masks_over_stack.b` | 222 | 2 | 1 | one mask over `K` | F | short |

### `base/linalg.py`, `base/common.py`

| Name | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `linalg._haar_sketch` | 553 | 11 | 1 | fixed Haar-orthonormal `M×M` matrix | M | yes |
| `linalg._check_pinned_operands` | 836 | 19 | 2 | shapes and counts of the pinned completions | V | yes |
| `common._supercore_real_slots` | 860 | 9 | 9 | boolean real-slot indicator: the mask multiply applied to host ones | P | yes |
| `common._select_real_slots` | 871 | 10 | 5 | supercores with padding set to 0 by `where` | D (with `_zero_the_padding`, `masked`, the `*_apply_*masks`) | role |

### Counts (67 helpers)

| Class | Count | Which, in short |
|---|---|---|
| M | 20 | the pad-safe scan steps and the TT sweep steps, `_reduce_left_to_right`, the grouped sweep, the zipper step, `_ut3_left_orthogonalized`, the two JVP rules, the two rank recurrences, the three block cores, the oblique step, `_group_sum`, `dev`, `_haar_sketch`, `kron_last` (once) |
| F | 4 | `_norm_sq_value`, `_inner_value`, `_ut3_map_real_weights.go`, `_masks_over_stack.b` |
| P | 33 | tree drilling, broadcasting over `K`, masks, jax wrappers, padding, rank specs, real-size clips |
| V | 2 | `_check_uniform_lift_factors`, `_check_pinned_operands` |
| D | 8 as their main class: the two plain scan steps, `_ufv_map_real_weights` and its `go`, the second `kron_last`, `ufv_operations._first_data_leaf`, `_masked_core_pair`, `_select_real_slots`. Eight P helpers are also duplicates: `_raw_sweep_step_masks`, `pad_to`, `bcast_mask`, `masked`, `_zero_the_padding`, `_broadcast_ranks_over_stack`, `_ut3_map_real_weights`, `ut3_operations._first_data_leaf` |
| X | 0 | none unreachable; the two plain scan steps are reached only through `ut3svd_supercores(content=None)`, which the library never passes (§3.1) |

Names mostly pass test 4. The failures are names for an implementation role: `bcast`, `bcast_sc`, `masked`, `go`, `b`,
`_pair_leaves`, `_depth_to_pair`, `_first_data_leaf`, `_weight_pair_backend`. The harder naming problem is the reverse:
one act (setting the padding to zero) under five names (§4).

---

## 3. The hardest cases

### 3.1 The uniform T3-SVD (`ut3_svd.py`, unshared path)

**Mathematics.** For `x = (B, G)`, max ranks `n̄_i`, `r̄_i`:
squash the tails; `B_i ← D_i` (down-orthogonal), `G ←` right-orthogonal chain; then for `i = 0..d-1`:
`G_i^{(ab),i} = U Σ Vᵀ`, keep `n̄_i` triplets, `B_i ← Vᵀ B_i`, `G_i ← U Σ`;
`G_i^{(a i),b} = U Σ Vᵀ`, keep `r̄_{i+1}`, `G_i ← U`, `G_{i+1} ← Σ Vᵀ G_{i+1}`.

**Layout of the file** (373 code lines; ragged `t3svd` 29, `_t3svd_shared` 57):

| Function | Line | Code lines | Role | What a reader should know |
|---|---|---|---|---|
| `ut3svd` | 47 | 37 | public entry | **Read first.** Entry mask, sharing dispatch, caps → cap masks, call the sweep, recompute the ranks with `ranks.compute_raw_sweep_ranks`, slice. |
| `ut3_rank_adjustment_sweep` | 129 | 7 | public | direction by reversal |
| `_reduce_left_to_right` | 158 | 26 | private | minimal masks → the same sweep with `skip_orthogonalization=True` |
| `_ut3svd_step` | 197 | 26 | scan body | **twin A** of the next; reached only when `content is None` |
| `_ut3svd_step_pad_safe` | 238 | 26 | scan body | the step the library runs |
| `_raw_sweep_step_masks` | 284 | 24 | host | the rank recurrence again, stepwise, for the step masks |
| `ut3svd_supercores` | 321 | 55 | public | `content=None` → plain twins; `content=(shape, masks)` → pad-safe twins |
| `_ut3svd_shared_step` / `_pad_safe` | 421 / 449 | 15 / 15 | scan bodies | **twin B** |
| `_ut3svd_shared_supercores` | 478 | 137 | private | §3.2 |

Which path the library takes: every library call passes `content` (`ut3svd` 98-100, 104-106; `_reduce_left_to_right`
181-183, 185-187), so the library always runs the pad-safe twins. The plain twins are reached only by calling the public
`ut3svd_supercores` without `content`, which only `tests/test_uniform_tucker_tensor_train.py:935-959` does. On that path the
output is not left-orthonormal on its real blocks at a degenerate point (round 1 measured a deviation of 1.0): **the plain
path is an exception to `ut3svd_supercores`'s own contract** ("left-orthogonal"), on a public function.

**One scan step in both variants** (Tucker half; the TT half differs in the same one line, 228 vs 274):

```python
# ut3_svd.py:213-222  (_ut3svd_step)
    G = xnp.einsum('...ij,...jak->...iak', Y, G)
    M = G.swapaxes(-2, -1).reshape(stack_shape + (r * r, n))
    U, ss_frame, Vt = xnp.linalg.svd(M, full_matrices=False)
    nb = ss_frame.shape[-1]
    U = xnp.concatenate([U, xnp.zeros(stack_shape + (r * r, n - nb))], axis=-1)
    ss_frame = xnp.concatenate([ss_frame, xnp.zeros(stack_shape + (n - nb,))], axis=-1)
    Vt = xnp.concatenate([Vt, xnp.zeros(stack_shape + (n - nb, n))], axis=-2)
    U = U * frame_mask.reshape(stack_shape + (1, -1))
    ss_frame = ss_frame * frame_mask
    Vt = Vt * frame_mask.reshape(stack_shape + (-1, 1))

# ut3_svd.py:259-268  (_ut3svd_step_pad_safe) -- identical except the SVD line and four extra xs
    G = xnp.einsum('...ij,...jak->...iak', Y, G)
    M = G.swapaxes(-2, -1).reshape(stack_shape + (r * r, n))
    U, ss_frame, Vt = linalg.pad_safe_svd(M, row1, col1)         # K = min(r*r, n) columns
    ...                                                           # the same seven lines
```

And the selection, twice in `ut3svd_supercores`:

```python
# ut3_svd.py:375-391
    if not skip_orthogonalization:
        if content is None:
            frame_supercore, tt_supercore = ut3_orthogonalization.down_orthogonalize_tucker_supercores(
                frame_supercore, tt_supercore)
            tt_supercore = orth.tt_right_orthogonalize(tt_supercore)
        else:
            shape_col = np.asarray(shape_c).reshape((d,) + (1,) * len(stack_c))
            frame_supercore, tt_supercore = ut3_orthogonalization.down_orthogonalize_tucker_supercores(
                frame_supercore, tt_supercore,
                row_mask=prefix_mask(shape_col, N), col_mask=tkm_c,
                out_mask=prefix_mask(n0_c, min(n, N)))
            n0_masks = prefix_mask(n0_c, tt_supercore.shape[-2])
            bond_in = prefix_mask(ttm_sq.sum(axis=-1), r)
            tt_supercore = orth.tt_right_orthogonalize(
                tt_supercore,
                pad_masks=ut3_orthogonalization._tt_left_sweep_pad_masks(
                    bond_in[::-1], n0_masks[::-1], rr_c[::-1]))
# ut3_svd.py:406-412
    if step_masks is None:
        Yf, (...) = xscan(_ut3svd_step, Y0, (frame_supercore, tt_supercore, frame_masks, tt_masks[1:]))
    else:
        Yf, (...) = xscan(_ut3svd_step_pad_safe, Y0,
            (frame_supercore, tt_supercore, frame_masks, tt_masks[1:]) + step_masks)
```

**What makes it hard.**

- *Test 6, two functions interleaved by a flag.* `content` selects between two computations at 367, 376 and 406; the
  reader must work out which branch is the library's.
- *Test 7, the same mathematics written more than once.* The step body twice (197, 238). The rank recurrence of the
  sweep twice: stepwise in `_raw_sweep_step_masks` (298-317, with `n0` and `rr` at 299-302) and whole in
  `ranks.compute_raw_sweep_ranks` (called at `ut3svd` 101-102, which then rebuilds the output masks from it).
- *Test 5, interleaving.* Inside the step, the mathematics (contract, SVD, push) is broken by six mask multiplies, of
  which one per SVD is the truncation (`ss *= mask`) and the rest clean output padding (`U *=`, Tucker `Vt *=`) or are
  redundant (TT `Vt *=`, since `Y_next = ss·Vt`).
- *Hand-reversed orientations.* The right sweep is a left sweep on the reversed chain, so its masks are passed reversed
  (`bond_in[::-1], n0_masks[::-1], rr_c[::-1]`, 391).
- The openings are not the problem: 23 reached against ragged's 22.

**Rewrite sketch**: the unshared T3-SVD written once, pad-safe always, as close to the ragged loop as fixed shapes allow.
Tested against `ut3svd` (identical results; see the checks table at the top); full file `r7/sketch_ut3svd.py`.

```python
def _t3svd_step(Y_Cxa, x):
    '''One mode of the T3-SVD sweep: push the bond remainder in, truncate the Tucker edge, truncate the TT bond.'''
    B_Cio, G_Caib, row1, col1, keep_n, row2, col2, keep_r = x
    xnp = get_backend(True, tree_contains_jax((Y_Cxa, B_Cio, G_Caib)))[0]
    C, r, n = G_Caib.shape[:-3], G_Caib.shape[-1], G_Caib.shape[-2]

    G_Cxib = contractions.contract('Cxa,Caib->Cxib', Y_Cxa, G_Caib)
    # Tucker edge: SVD of the up-matricization (x b, i); keep the first n_out triplets
    U, s_tk, Vt = linalg.pad_safe_svd(G_Cxib.swapaxes(-2, -1).reshape(C + (r * r, n)), row1, col1)
    k = n - s_tk.shape[-1]                                            # pad to width n: fixed shapes under scan
    U, s_tk, Vt = (xnp.pad(U, [(0, 0)] * (U.ndim - 1) + [(0, k)]), xnp.pad(s_tk, [(0, 0)] * (s_tk.ndim - 1) + [(0, k)]),
                   xnp.pad(Vt, [(0, 0)] * (Vt.ndim - 2) + [(0, k), (0, 0)]))
    s_tk = s_tk * keep_n                                              # the Tucker truncation
    B_Cuo = contractions.contract('Cui,Cio->Cuo', Vt, B_Cio)
    G_Cxub = (U * s_tk[..., None, :]).reshape(C + (r, r, n)).swapaxes(-1, -2)
    # TT bond: SVD of the left unfolding (x u, b); keep the first r_out triplets
    U, s_tt, Vt = linalg.pad_safe_svd(G_Cxub.reshape(C + (r * n, r)), row2, col2)
    s_tt = s_tt * keep_r                                              # the TT truncation
    return s_tt[..., :, None] * Vt, (B_Cuo, U.reshape(C + (r, n, r)), s_tk, s_tt)


def ut3svd(data, max_tucker_ranks=None, max_tt_ranks=None, assume_orthogonal=False, sharing=None):
    B, G = ut3_masking.ut3_apply_masks(data)                         # zero padding in: pad_safe_svd's precondition
    shape, (tkm, ttm) = data[2], data[3]
    ...                                                               # the sharing dispatch, unchanged
    G = tt_operations.tt_squash_tails(G)

    # host: the sweep's ranks, step by step (one recurrence; it also gives the output ranks)
    cap_n = _cap_ranks(tkm.sum(axis=-1), max_tucker_ranks, d)
    cap_r = _cap_ranks(ttm.sum(axis=-1), max_tt_ranks, d + 1)
    bond_in = np.stack([one] + list(ttm.sum(axis=-1)[1:-1]) + [one])                        # squashed tails
    n0 = np.minimum(tkm.sum(axis=-1), shape_col)                                             # after down-orth
    rr = bond_in.copy()
    for i in range(d - 1, 0, -1):                                                            # after right-orth
        rr[i] = np.minimum(rr[i], n0[i] * rr[i + 1])
    n_out, r_out = [], [rr[0]]
    for i in range(d):                                                                       # the L->R sweep, capped
        n_out.append(np.minimum(np.minimum(n0[i], r_out[i] * rr[i + 1]), cap_n[i]))
        r_out.append(np.minimum(np.minimum(r_out[i] * n_out[i], rr[i + 1]), cap_r[i + 1]))
    n_out, r_out = np.stack(n_out), np.stack(r_out)
    P = prefix_mask
    steps = (_kron_mask(P(r_out[:-1], r), P(rr[1:], r)), P(n0, n), P(n_out, n),        # Tucker SVD: rows, cols, keep
             _kron_mask(P(r_out[:-1], r), P(n_out, n)), P(rr[1:], r), P(r_out[1:], r)) # TT SVD:     rows, cols, keep

    if not assume_orthogonal:                                         # right-orthogonalize, pad-safe
        B, G = ut3_orthogonalization.down_orthogonalize_tucker_supercores(B, G, row_mask=P(shape_col, N), col_mask=tkm)
        G = orth.tt_right_orthogonalize(G, pad_masks=ut3_orthogonalization._tt_left_sweep_pad_masks(
            P(bond_in, r)[::-1], P(n0, G.shape[-2])[::-1], rr[::-1]))
        B, G = (pad the Tucker width back to n)

    _, s0, _ = xnp.linalg.svd(G[0].reshape(C + (r, n * r)), full_matrices=False)   # the first bond's spectrum
    Yf, (B, G, s_tk, s_tt) = xscan(_t3svd_step, eye_C(r), (B, G) + steps)
    G = xnp.concatenate([G[:-1], contractions.contract('Caib,Cbc->Caic', G[-1], Yf)[None]], axis=0)
    n2, r2 = int(np.max(n_out)), int(np.max(r_out))
    return (B[..., :n2, :], G[..., :r2, :n2, :r2], shape, (P(n_out, n2), P(r_out, r2))), s_tk[..., :n2], (s0 ⊕ s_tt)[..., :r2]
```

What the sketch keeps: pad-safety at every SVD that keeps a basis (so the output is left-orthonormal at degenerate points);
the per-step masks; fixed shapes under `scan` (the pad back to width `n`); the truncation (`s *= keep`), the options
(`max_*_ranks` scalar, per edge or per stack element; `assume_orthogonal`; `sharing`, whose branch is unchanged); the output
masks and spectra. It uses `n_out` and `r_out` as the "keep" masks where the code uses the cap masks; these agree because
`pad_safe_svd` returns `s[q:] = 0` exactly and `n_out = min(q, cap)`.

What it drops, and why each is allowed:

| Dropped | Where today | Why |
|---|---|---|
| The plain twins and the `content=None` branches | 197-235, 376-379, 406-408 | exception to the output contract at degenerate points |
| `U *= mask`, Tucker `Vt *= mask` | 220, 222, 229 (and 266, 268, 275) | clean output padding only |
| TT `Vt *= mask` | 231, 277 | redundant: `Y_next = s·Vt`, and `s` is already masked |
| `out_mask` on the down-orthogonalization and the right sweep | 385; inside `_tt_left_sweep_pad_masks` | cleans output padding only (§3.3, checked) |
| The second evaluation of the recurrence (`ranks.compute_raw_sweep_ranks` and the mask rebuild) | 101-102, 118-119 | the stepwise recurrence already yields `n_out`, `r_out` |
| `ss_tt0 * tt_masks[0]` | 400 | cleans reported values in padded slots |

The public `ut3svd_supercores(cores, rank_truncation_masks, squash_tails_first, skip_orthogonalization, content)` can keep
its signature with `content` made required (it is the input's masks: the sweep cannot be pad-safe without knowing which
slots are real), or the sweep body above can live in it and `ut3svd` call it. Either way there is one sweep.

**Honest cost.** Compiled program: the same SVD calls in the same order (the sketch matched `ut3svd` bit for bit in my
tests), six fewer elementwise passes per mode. No new repetition. The test at `tests/test_uniform_tucker_tensor_train.py:916`
exercises the plain path and would change. Unsure: whether some caller relies on `ut3svd` output padding being exactly
zero (stack elements of lower rank keep nonzero entries between their real rank and the sliced width `n2`).

### 3.2 The grouped uniform T3-SVD (`_ut3svd_shared_supercores`, ut3_svd.py:478-670)

**Mathematics** (Molozhavenko–Rakhuba Algorithm 1, as ragged `_t3svd_shared` writes it at t3_svd.py:223-285): right-orthogonalize; tie
the factors; (1) left-to-right TT rounding with the Tucker steps skipped; (2) one lossless right sweep returning every
center `H_i`; (3) per group, one truncated SVD of `[W2(H_{i1}) | … | W2(H_{ik})]`, the rotation applied to the shared
factor once and to each group core; (4) lossless left re-orthogonalization.

**Current code.** The ragged phases are recognisable, each preceded by a selection:

```python
# ut3_svd.py:602-607 (phase 1)
    if ph is None:
        Yf, (rounded_tt, ss_tt_scan) = xscan(_ut3svd_shared_step, Y0, (tt_supercore, tt_masks[1:]))
    else:
        Yf, (rounded_tt, ss_tt_scan) = xscan(
            _ut3svd_shared_step_pad_safe, Y0,
            (tt_supercore, tt_masks[1:], ph['row1'], ph['col1']))
# ut3_svd.py:628-637 (phase 3, inside the loop over groups)
        if ph is None:
            Y, ss, _ = xnp.linalg.svd(M, full_matrices=False)
        else:
            col_blocks = []
            for ii in group:                     # per-mode kron of the phase-2 bond masks
                k2 = (prefix_mask(ph['r2'][ii], r)[..., :, None]
                      & prefix_mask(ph['r2'][ii + 1], r)[..., None, :])
                col_blocks.append(k2.reshape(k2.shape[:-2] + (-1,)))
            Y, ss, _ = linalg.pad_safe_svd(
                M, ph['n0m'][group[0]], np.concatenate(col_blocks, axis=-1))
```

The same `if ph is None` appears at 563 (pre-orthogonalization), 602 (phase 1), 612 (phase 2), 628 (phase 3), 654 (phase
4). The dictionary `ph` (559-561, 11 keys) is built by a 37-line host block (524-561) that re-derives the four phase
recurrences of `ranks.compute_raw_sweep_ranks(…, sharing=)` (ranks.py, the grouped branch), which `ut3svd` then calls
again (108-110).

**What makes it hard.** Test 6 (five flag branches, each choosing between two computations), test 7 (the grouped
recurrence written twice; the step body written twice), test 5 (the host recurrence sits between the setup and phase 1,
and its intermediate names `rin`, `r2`, `n3`, `r4`, `n0m` are read 40 to 130 lines later through dictionary keys).

**Rewrite sketch** (not run; the same moves as §3.1):

```python
def _ut3svd_shared_supercores(cores, input_masks, cap_masks, groups, skip_orthogonalization=False):
    B, G = cores
    shape, tkm, ttm = input_masks
    ranks_ = ranks.raw_sweep_phase_ranks(shape, tkm.sum(-1), ttm.sum(-1), cap_masks, groups)   # host: n0, rr, rin, r2, n3, r4
    G = tt_operations.tt_squash_tails(G)
    if not skip_orthogonalization:
        B, G = (pad-safe down-orthogonalization and right sweep, as in §3.1)
    B = B[np.asarray(group_reference_index(groups, d))]                    # tie the factors (the ragged re-assign)

    # phase 1: TT rounding, Tucker steps skipped
    Yf, (G, s_tt) = xscan(_tt_round_step, eye_C(r), (G, P(ranks_.rin[:-1], r) ⊗ P(ranks_.n0, n), P(ranks_.rr[1:], r), P(ranks_.rin[1:], r)))
    G = G with Yf pushed into its last core
    # phase 2: every center of the rounded tensor
    G, H = orth.tt_right_orthogonalize(G, return_variation_cores=True, pad_masks=right_sweep_masks(ranks_.rin, ranks_.n0, ranks_.r2))
    # phase 3: one truncated SVD per group
    for group in groups:
        M = xnp.concatenate([up_matricization(H[i]) for i in group], axis=-1)
        Y, s_g, _ = linalg.pad_safe_svd(M, P(ranks_.n0[group[0]], n), concat(P(ranks_.r2[i], r) ⊗ P(ranks_.r2[i+1], r) for i in group))
        Y = pad_to_width(Y, n) * P(ranks_.n3[group[0]], n)                 # the truncation: Y is applied directly here
        B_g = contract('Cux,Cuo->Cxo', Y, B[group[0]])
        for i in group: B[i], G[i], s_tk[i] = B_g, contract('Caub,Cux->Caxb', G[i], Y), s_g
    # phase 4: restore left orthogonality
    G = orth.tt_left_orthogonalize(G, pad_masks=left_sweep_masks(ranks_.r2, ranks_.n3, ranks_.r4))
```

One host function returning the per-phase ranks (one home for the grouped recurrence, used both for the step masks and for
the output masks) replaces the 37-line block and the second call. `Y *= group_mask` stays: in phase 3 `Y` is applied
directly, so the masked `Y` is the truncation (642). **Cost:** `ranks.compute_raw_sweep_ranks` would either return the
intermediate ranks or call the new function; that is a change to `ranks.py`, outside this lane. Not run.

### 3.3 `pad_safe_svd` and the `out_mask` threading

**Specification as mathematics.** Given `A ∈ ℝ^{N×M}`, row mask `ρ ∈ {0,1}^N` (`n` real rows), column mask
`γ ∈ {0,1}^M` (`m` real columns), with `A` zero off the real block, `q = min(n, m)`, `K = min(N, M)`: return `U ∈ ℝ^{N×K}`,
`s ∈ ℝ^K`, `Vᵀ ∈ ℝ^{K×M}` such that

1. `A = U diag(s) Vᵀ`;
2. `U[:, :q]` is supported on the real rows and has orthonormal columns; `Vᵀ[:q]` is supported on the real columns and has
   orthonormal rows; `s[:q]` are the singular values of the real block `A_{ργ}`, descending, zeros included: the first
   `q` triplets are an economy SVD of the real block;
3. `s[q:] = 0`.

No tolerance is used; the masks may differ per batch element and may be traced.

**Where it is stated.** In two places that agree: the docstring (linalg.py:575-598, "the contract … `pad → svd → unpad ==
svd of the unpadded n x m real block`", then three bullets) and `docs/pad_safe_svd.tex` Definition "Pad-safe SVD"
(sec. "The output contract"). A reader finds it.

**Is the body readable against it?** With the design record, yes. The body (669-723) is one function in four commented
steps (sketch and permute pads to trailing pivots, QR; one augmented SVD with pinned pads; classify and sort; rebuild `V`
from `AᵀU`) matching the four steps of the tex. Without the tex the reader cannot see *why* each step gives the contract (the
docstring says "load-bearing details -- do not simplify"). This is a hard algorithm stated well; it is not where the
lane's difficulty lies.

**The precondition and the threading.** The contract assumes `A` is zero off the real block ("padded rows/columns
identically zero", linalg.py:567; round 1 measured that junk there changes the real singular values). The callers thread
an `out_mask` that zeros the "don't-care" columns `U[:, q:]` after each SVD:

```python
# tt_orthogonalization.py:47-53 (_tt_left_step_pad_safe)
    G1, row_mask, col_mask, out_mask = x
    ...
    U, ss, Vt = linalg.pad_safe_svd(H0.reshape(lead + (rL * n, rR)), row_mask, col_mask)
    L0 = (U * out_mask[..., None, :]).reshape(lead + (rL, n, rR))    # K = rR statically (rL*n >= rR)
# ut3_orthogonalization.py:145-150 (down_orthogonalize_tucker_supercores), and the same at 200-206 (up)
    if row_mask is None:
        U_o_x, ss, WT_x_i = xnp.linalg.svd(M_o_i, full_matrices=False)
    else:
        U_o_x, ss, WT_x_i = linalg.pad_safe_svd(M_o_i, row_mask, col_mask)
        if out_mask is not None:
            U_o_x = U_o_x * out_mask[..., None, :]
```

The third mask stack is built in `_tt_left_sweep_pad_masks` (ut3_orthogonalization.py:115, 121-122) and passed at
`ut3_svd.py` 385, 572; `ut3_orthogonalization.py` 176, 229; `fv_conversions.py` 228, 263. The stated reason: "keeps the pushed
chain bitwise-clean for the next step's pad-safe SVD" (tt_orthogonalization.py:44-45; `fv_conversions.py:195-196`;
`pad_safe_svd.tex` sec. "Integration into the T3 sweeps", "A bitwise-clean chain").

**That reason does not hold, as far as I can trace and test.** The columns `U[:, q:]` sit on the output bond. The next
pad-safe SVD's input is never that core: it is a carry, `s Vᵀ G_next` (or `Y G` in the T3-SVD scan), and the dirty bond is
contracted against `Vᵀ[:q]`, which is bitwise zero on padded columns, while `Vᵀ[q:]` meets `s[q:] = 0`. The
masks agree because the `out_mask` and the next step's column mask come from the same recurrence. Checked (`outmask_check.py`):
with every `out_mask` removed, the padding of every `pad_safe_svd` input is exactly 0.0, and `ut3svd` and
`ut3_orthogonal_representations` give the same real blocks (frame residuals 1e-15, consistency 1e-15, dense difference 0.0),
unshared and shared, at degenerate points. What changes is the frames' padding: it holds pad coordinate vectors (entries of
size 1.0) instead of zeros (`outmask_check2.py`). So `out_mask` cleans output padding, which Nick has called don't-care.

**Sketch, both sides.**

*Callers, without `out_mask`.* `_tt_left_step_pad_safe` becomes the ragged step with one SVD call changed:

```python
def _tt_left_step_pad_safe(H0, x):
    G1, row_mask, col_mask = x
    xnp = get_backend(True, tree_contains_jax((H0, G1)))[0]
    lead, (rL, n, rR) = H0.shape[:-3], H0.shape[-3:]
    U, ss, Vt = linalg.pad_safe_svd(H0.reshape(lead + (rL * n, rR)), row_mask, col_mask)
    return xnp.einsum('...x,...xj,...jbk->...xbk', ss, Vt, G1), (U.reshape(lead + (rL, n, rR)), H0)
```

and `out_mask` leaves `down_/up_orthogonalize_*_supercores` (131, 149-150, 188, 205-206), `_tt_left_sweep_pad_masks` returns
`(rows, cols)`, and the six call sites lose an argument.

*`pad_safe_svd`, masking its own input.* Independently of the above, three lines after the mask broadcast (after 682):

```python
    A = A * (row_mask[..., :, None] & col_mask[..., None, :]).astype(A.dtype)   # the real block, zero-padded
```

turn the precondition into part of the definition: "the pad-safe SVD of the real block of any padded matrix".
`pad_safe_pinned_completion` already does this (linalg.py:1077-1079). In this lane it removes no caller code, because every
chain begins with an entry mask that the contractions before the first SVD need anyway; its value is a shorter
contract. Cost: one elementwise multiply per call, against two QRs and an SVD.

**Honest cost of dropping `out_mask`.** Frames would carry nonzero padding. Every frame consumer in this lane masks on entry
(`utv_*` 467, 514, 559, 597; `ufv_lift_factors` 589; residuals 288, 334). `utv_to_ut3` does not mask the frame, but its
blocks' padded slots land in the doubled T3's padded slots, which `ut3svd` masks on entry. **Not checked:** frame consumers
outside the lane (the sampling engine, geometries, frontends). The tex and three comments would need rewording. The
redundancy rests on two examples plus the argument above, not a proof.

### 3.4 Masks: a few facts, many homes

The facts a reader needs, and where each is implemented:

| Fact | Implemented at | How many homes, under what names |
|---|---|---|
| A mask marks the real slots of an edge; `rank = mask.sum(-1)` | `common.prefix_mask` :809; `ut3_masking.ut3_make_masks` :25; `ufv_masking.ufv_make_frame_masks` :64 | one primitive and two thin builders: fine |
| Zero the padding (apply the masks) | `ut3_apply_masks` (ut3_masking:52, einsum), `ufv_apply_frame_masks` (ufv_masking:89, reshape-multiply), `ufv_apply_variations_masks` (:146); and by `where`: `common._select_real_slots` :871, `ufv_operations._zero_the_padding` :307, `utv_corewise_inner.masked` :439; wrapped again as `ut3_linalg._masked_core_pair` :330 | **one act, six names, two mechanisms.** A reader cannot tell from `_select_real_slots`, `_zero_the_padding`, `masked` and `_masked_core_pair` that they do the same thing. The `where` forms differ from the multiply only for `nan`/`inf` in padding (finite input is the caller's job). |
| The real-slot indicator of a whole supercore | `common._supercore_real_slots` :860 (the multiply applied to host ones) | one home |
| After an SVD-based sweep the real slots are a prefix, of length given by a rank recurrence | `ranks.compute_raw_sweep_ranks` (unshared and grouped), `ranks.compute_orthogonal_representation_ranks`, `ut3_orthogonalization._left_/_right_orthogonalized_tt_ranks` :81, :90, inline in `ut3_down_/up_orthogonalize_*` :171, :223, `ut3_svd._raw_sweep_step_masks` :298-317, `ut3_svd` 531-558, `fv_conversions` 207-215 | **the right-sweep bond recurrence `r_i ← min(r_i, n_i r_{i+1})` alone is written seven times** (ut3_orth:94-95; ut3_svd:301-302, 534-535, 547-548; ranks.py twice; fv_conversions:213-214). Each sweep's recurrence exists once whole (for the output masks) and once stepwise (for the per-step SVD masks). |
| Per-step SVD masks = Kronecker of the incoming bond's real slots with the middle edge's | `_tt_left_sweep_pad_masks` :118-119; inline at ut3_svd 310, 314, 543, 633-635; ut3_orth 224; fv_conversions 258-259 | six inline copies of a two-line Kronecker of masks |
| Variation masks are the frame masks shifted (`left[:-1]`, `right[1:]`) | `ufv_masking.ufv_variation_masks` :27 | **one home, and its docstring says why.** A model. |
| A `K` stack repeats the frame's masks | `ufv_masking._masks_over_stack` :209 and its wrapper `ufv_variation_masks_over_stack` :195; `utv_corewise_retract.bcast_mask` :410; inline at `utv_to_ut3` 233-235; `utv_retract.bcast_over_K` :365 (ranks) | four homes in this lane |

### 3.5 Nested functions in `utv_operations.py`

Two quoted:

```python
# utv_operations.py:266-268, inside utv_to_ut3
    def bcast(sc):  # frame supercore (d,)+C+(core) -> (d,)+K+C+(core): insert |K| size-1 axes after d
        return xnp.broadcast_to(sc.reshape(sc.shape[:1] + (1,) * n_K + sc.shape[1:]),
                                sc.shape[:1] + tuple(ss[:n_K]) + sc.shape[1:])

# utv_operations.py:283-293, inside utv_to_ut3
    def mid_cores():      # the full block-bidiagonal core (ragged-middle), vectorized over [1:-1]
        nd = d - 2
        Gtop = xnp.concatenate([
            xnp.concatenate([R[1:-1], Z(nd, rR, nD, rL)], axis=-1),            # [R, Z001] -> (rR, nD, rR+rL)
            xnp.concatenate([ttv[1:-1], L[1:-1]], axis=-1),                    # [H, L]    -> (rL, nD, rR+rL)
        ], axis=-3)
        Gbot = xnp.concatenate([
            xnp.concatenate([Z(nd, rR, nU, rR), Z(nd, rR, nU, rL)], axis=-1),
            xnp.concatenate([U[1:-1], Z(nd, rL, nU, rL)], axis=-1),            # [U, Z111]
        ], axis=-3)
        return xnp.concatenate([Gtop, Gbot], axis=-2)
```

`first_core`, `mid_cores`, `last_core` are sub-steps of the mathematics: the three block shapes of eqs. 49-52, in the same
order and with the same block names as ragged `tv_to_t3` (291-334). They are nested only to close over `R, L, U, ttv, Z`.
`bcast`, `bcast_over_K`, `bcast_sc`, `bcast_mask` and `masked` are layout fragments: four spellings of "insert the `K`
axes after `d`" and one of "zero the padding" (§3.4). Of the eight, three are mathematics and five are plumbing that has a
library home already (`_masks_over_stack`, `ufv_apply_variations_masks`).

---

## 4. Habits

1. **Two computations behind one flag, where one of them breaks the contract.** `content=None` (ut3_svd 367-412), `ph is None`
   (563, 602, 612, 628, 654), `row_mask is None` (ut3_orth 145, 200), `pad_masks is None` (tt_orth 86), `uniform_masks is None`
   (fvc 217, 239, 252). *Guidance:* when one variant is what keeps a function's contract at degenerate points, it is the
   function; do not keep the other beside it behind `None`. A ragged/uniform split is a different matter: those are two
   representations, and the shared step may stay shared.
2. **A rank recurrence rewritten wherever per-step masks are needed.** §3.4. *Guidance:* a sweep's rank recurrence has one
   home that returns the intermediate ranks; the per-step masks and the output masks are both read from it.
3. **Cleaning output padding, explained as a need.** `out_mask` (§3.3); `U *=`, `Vt *=` in the scan steps (ut3_svd 220-231,
   266-277, 440-442, 469-471); `_select_real_slots` on outputs (utv 328-329, 415-416); exit masks of the lift (utv 731, 757);
   masked reported spectra (ut3_svd 124-125, 400, 596, 664; ufvo 608, 621). The comments claim the next step needs them.
   *Guidance:* mask where a sum runs over a padded index (entry), not where a result leaves; say which.
4. **The same small act under many names.** Zeroing padding (six names), broadcasting masks over `K` (four), padding and
   stacking ragged cores (three: `_pad_stack`, `pad_to`, `*_change_core_shapes`), drilling to the first leaf (two
   `_first_data_leaf`), real-slot weight maps and `kron_last` (two each). *Guidance:* before writing a three-line helper, look for
   the one that exists; a new name is a claim of a new act.
5. **"The boundary bond has one real slot, at slot 0" written into uniform code whose ragged twin is general.** `utv_to_ut3`
   297-300 and `ufv_lift_factors` 610-611 (§6, D1-D2). Both give wrong answers with tails. *Guidance:* tails are arbitrary in
   this library; a boundary slot is a mask like any other.
6. **Right sweeps as left sweeps on reversed inputs, with the reversal at each call.** `[::-1]` on three mask arrays at ut3_svd
   391, 578, 619; ut3_orth 257-258; fvc 248. *Guidance:* reverse inside the right sweep, once, as `tt_right_orthogonalize`
   already does for the cores.

---

## 5. Models

| Function | What it does right |
|---|---|
| `utv_oblique_gauge_projection` :500 with `_utv_oblique_gauge_step` :486 | The ragged loop (tv_operations 182-200) line for line: the Tucker step vectorized over `d`, the TT step a scan whose carry is the ragged loop's `X`. Masks once at entry; the step is named for what it is. |
| `utv_orthogonal_gauge_projection` :449 | Two gram-and-subtract pairs, the ragged formulas with a leading `d`. |
| `utv_project_ut3_onto_tangent_space` :580 | Each line is one step of the projection, commented with its formula. |
| `ut3_inner_product` :138 | Mask, squash, absorb, zipper scan: the mathematics in order, nothing else. |
| `ut3_down_orthogonalize_tucker_cores` :157 (and `up`) | Entry mask, host rank, one pad-safe SVD, output mask: the uniform cost of the mathematics and nothing more (apart from `out_mask`). |
| `ufv_masking.ufv_variation_masks` :27 | One home for an off-by-one convention, with the reason. |
| `ut3_add` :61, `ut3_kronecker_weights` :360 | The mask algebra stated as the mathematics (direct sum concatenates, Kronecker Kroneckers) and explained once. |
| `pad_safe_svd` | A hard mathematical function with one specification, one body and a derivation record. |

---

## 6. Deviations from a clean specification

| # | Deviation | Where | Status |
|---|---|---|---|
| D1 | `utv_to_ut3(include_shift=True)` adds only column 0 of the last left core into `H` ("its rank-1 right boundary"); ragged adds the whole `L_{d-1}`. With tails (`r_d > 1`) the result is wrong: difference 26 on a tensor of size 65. Hence `utv_retract` at such a frame is wrong. Reachable through `ut3_orthogonal_representations(…, squash_tails=False)` (uniform_frame_variations_format.py:1103). | utv_operations.py:297-300 | **checked** (`tails_check.py`) |
| D2 | `ufv_lift_factors`' last-slot pass-through is a single 1 at `(0, 0)`; ragged uses `Ġ_{d-1} = H_{d-1}` (the identity). With tails the last lifted core is wrong on real slots: difference 1.85. The fix is the identity on the real slots of bond `d`. | ufv_operations.py:610-611 | **checked** (`tails_lift.py`) |
| D3 | `ut3svd_supercores` without `content` is not left-orthogonal at degenerate points, which its docstring promises. | ut3_svd.py:321-418 | round 1 measured |
| D4 | `utv_to_ut3` raises for `d = 1`; ragged `tv_to_t3` handles it (tv 281-287). | utv_operations.py:306-312 | read |
| D5 | Rank recurrences held in two forms (whole and stepwise) for every sweep. | §3.4 | read |
| D6 | Comments and the design record say `out_mask` is needed by the next pad-safe SVD; it is not (on the cases checked). | tt_orth 44-45; fvc 195-196; ut3_orth 139-141; pad_safe_svd.tex sec. "Integration" | checked on two cases |
| D7 | Stale docstrings: `_ut3_left_orthogonalized` says "there is no `ut3_norm`/`ut3_inner` twin" (183-189), both exist at 251, 269; `ut3_inner_product` says orthogonalization is "the frontend's job" (141), while `ut3_inner` does it in the backend. | ut3_linalg.py | read |
| D8 | Real-slot selection spelled two ways: boolean index (`ut3_to_t3` 168-177) and `np.argwhere` (`ut3frame_to_t3frame` 170-182, `ut3variations_to_t3variations` 285-293). | conversions | read |
| D9 | The clip of the lift's pseudo-inverses is evaluated at each block's real size (`_real_rcond`) so that the uniform layer keeps "exactly the singular values the ragged one keeps" (501): code that exists for agreement with ragged, not for the mathematics. | ufv_operations.py:494-503, 605, 618 | read |
| D10 | Unused `xnp` lookups. | ut3_orthogonalization.py:237-238, 250-251 | read |

---

## 7. Not determined

- Whether frame consumers outside this lane (sampling engine, geometries, frontends) need frames with clean padding;
  this decides whether `out_mask` can go (§3.3).
- That `out_mask` never reaches a later SVD's input in general: argued in §3.3 and checked on two degenerate examples
  (unshared `d = 4`, shared `d = 3`), not proven.
- The grouped sketch (§3.2) was not run. The unshared sketch was run on six cases (numpy) and one under `jax.jit`, not on
  the full test suite.
- Whether D1 and D2 are reached by any library workflow today (the optimizers use squashed frames, I believe; not traced),
  and whether other uniform functions outside this lane assume a one-slot boundary.
- Whether the ragged `t3_norm` gradient is NaN at some degenerate points (my one example was finite), which would say
  whether the custom JVP belongs to both layers or only to the uniform one.
- Performance effects were reasoned, not measured: the §3.1 sketch makes the same SVD calls and drops six elementwise
  passes per mode.
