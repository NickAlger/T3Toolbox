# Lane D: the ragged algebra backend

Files (all under `t3toolbox/backend/algebra/`): `t3_constructors`, `t3_conversions`, `t3_operations`,
`t3_linalg`, `t3_orthogonalization`, `t3_svd`, `tt_operations`, `tt_orthogonalization`, `tv_operations`,
`fv_operations`, `fv_conversions`, `stacking`, `ranks`. 6,949 lines; about 2,300 of code.

Counts in the tables are from `grep -w` over `t3toolbox/` (other modules than the definer), `tests/`,
and `examples/ + docs/` excluding `docs/_build`. Mentions in docstrings are included, so a count is an
upper bound on real calls; where it mattered (dead code, single callers) I read the hits. Nothing was run
except one 3,000-case numerical check (F2).

---

## 1. Map

What each module holds, in mathematical terms:

| Module | Mathematics |
|---|---|
| `t3_constructors` | the zero T3, the all-ones rank-1 T3, a T3 with Gaussian cores. |
| `t3_conversions` | maps out of / into the T3 format: dense tensor, flat vector of core entries, plain TT (Tucker absorbed), TT with identity Tucker factors, CP → T3 (superdiagonal TT cores). |
| `t3_operations` | structural maps on core tuples: segment / concatenate the mode chain, broadcast core stacks, pad/truncate Tucker cores, stack/unstack (forward to `stacking`), sum over tensor modes (contract a mode with the ones vector), and diagonal edge weights (absorb, combine for `+` and `⊙`). |
| `t3_linalg` | linear algebra of the represented tensor: `x+y` (direct sum of cores), sum over a stack, scaling, ⟨x,y⟩, ‖x‖, the Hadamard product `x⊙y` (exact Khatri–Rao, and three truncating methods), `x+s`, weighted norms; and the derivatives of θ ↦ ⟨z, Φ(θ)⟩ in the raw cores: gradient, a precomputed sweep, the Hessian applied to directions. |
| `t3_orthogonalization` | gauge moves: orthonormalize Tucker factors (push R up), orthonormalize TT cores left/right (via `tt_orthogonalization`), up-orthonormalize TT cores (push into Tucker), single-edge SVD steps (Tucker edge, TT bond, up, down), "orthogonal except one core", and the orthogonality residual. |
| `t3_svd` | T3-SVD (orthogonalize, one truncating left-to-right sweep), its grouped (shared-factor) variant, the lossless rank-reduction sweep, the projection onto the shared format, and dense HOSVD / TT-SVD / T3-SVD. |
| `tt_operations` | on a bare TT chain (ragged tuple or uniform supercore): reverse, squash boundary bonds, pad cores, the zipper (left/right partial contractions of two chains) and its directional derivative. |
| `tt_orthogonalization` | left/right orthogonalization of a TT chain by a scan of left-SVD-pair steps; optionally returns the "center" cores; a pad-safe uniform variant. |
| `fv_conversions` | (frame, variations) ↔ T3: the corewise frame `(B,G,G,G)`, one single-core-replacement term, and the orthogonal representation (Algorithm 11: frame + gauged variations), with a uniform pad-safe branch. |
| `fv_operations` | on frames and variations: shapes, zero/random/unit/from-vector variations, frame reversal, orthogonality and consistency residuals (with heavy robustness machinery), the zero-point frame (seeded Haar Tucker factors), center factors `(H_i, S_i^T, T_i)`, damped lift factors, and the tangent metric weights. |
| `tv_operations` | on tangent vectors at a frame: to dense, to the doubled-rank T3, orthogonal and oblique gauge projections, projection of a T3 / dense tensor onto the tangent space, the lift to raw cores and its transpose, stack/unstack of the `K` and `C` axes, gauge residual, retraction (doubled-rank T3 + T3-SVD). |
| `ranks` | integer bookkeeping: normalize a rank-cap spec; structurally minimal ranks (also shared); oversampled working ranks; edge condition numbers and rank continuation (paper §5.4.1); the ranks the T3-SVD and the orthogonal-representation sweeps produce (needed to build uniform masks statically); manifold dimension; a minimality check for frames. |
| `stacking` | a nested tuple of objects ↔ one object with leading stack axes; tree utilities. |

How they call each other (arrows = imports used for real calls, not docstrings):

```
tt_operations ── (base: common, contractions, linalg)
tt_orthogonalization → tt_operations, linalg
t3_operations → tt_operations, stacking, linalg
t3_conversions → t3_operations
t3_orthogonalization → tt_orthogonalization, linalg
ranks → sharing (validate_sharing, nontrivial_groups only)
t3_svd → t3_orthogonalization, tt_orthogonalization, tt_operations, ranks, sharing, linalg
fv_conversions → t3_orthogonalization, tt_orthogonalization, tt_operations, ut3_orthogonalization (uniform branch)
fv_operations → tt_operations, tt_orthogonalization, contractions, linalg, corewise
t3_linalg → t3_operations, t3_constructors, tt_operations, t3_orthogonalization, tt_orthogonalization,
            t3_svd, fv_conversions, ranks, contractions, linalg
tv_operations → t3_conversions, fv_conversions, fv_operations, t3_linalg (incl. a private function),
                t3_svd, sharing, stacking, tt_operations, contractions
```

Note the cycle that shapes `fv_operations`: `t3_linalg → ranks → sharing → fv_operations`, so
`fv_operations` cannot import `t3_linalg`; it carries its own copies of TT direct-sum and left-orthogonal
norm (fv_operations.py:232-235 says so).

---

## 2. Call stacks

**A. `TuckerTensorTrain.t3svd(max_tt_ranks=…)`** (the rounding every retraction uses)

| depth | function | file:line | adds |
|---|---|---|---|
| 0 | `TuckerTensorTrain.t3svd` | tucker_tensor_train.py:4298 | safe-mode tie check, re-wrap |
| 1 | `t3svd` | t3_svd.py:35 | normalize caps; sharing dispatch; squash tails; orthogonalize; the sweep loop (12 lines — the algorithm) |
| 2 | `ranks.normalize_max_ranks` | ranks.py:32 | int/None/sequence → tuple |
| 2 | `tt_squash_tails` → `_tt_squash_tails_ragged` | tt_operations.py:47 → :66 | **forward** (polymorphic dispatch) → ones contraction |
| 2 | `t3_down_orthogonalize_tucker_cores` → `xmap(_down_orthogonalize_tucker_cores_step)` | t3_orthogonalization.py:165 → :144 | backend boilerplate → one SVD + one einsum |
| 2 | `tt_right_orthogonalize` → `tt_reverse`, `tt_left_orthogonalize` → `xscan(_tt_left_step)` | tt_orthogonalization.py:115 → :58 → :25 | reverse trick → scan → per-core step |
| 3 | `linalg.left_svd_pair` → `left_svd` → `truncated_svd` → `xnp.linalg.svd` | linalg.py:358 → :236 → :89 | push remainder (1 einsum) → reshape → rank selection |
| 2 | per site: `t3_down_svd_tt_core` | t3_orthogonalization.py:299 | tuple replace + 2 einsums |
| 3 | `linalg.up_svd` → `left_svd` → `truncated_svd` | linalg.py:318 | swapaxes → reshape → svd |
| 2 | per bond: `t3_left_svd_tt_core` | t3_orthogonalization.py:214 | tuple replace (+ an unused-here last-core branch) |
| 3 | `linalg.left_svd_pair` → `left_svd` → `truncated_svd` | | |

Five levels from `t3svd` to LAPACK for one bond step; the levels `t3_left_svd_tt_core` (tuple
bookkeeping), `left_svd_pair` (one einsum), `left_svd` (one reshape) each add one small thing. The
mathematics has two levels: the sweep, and "SVD the unfolding, keep r, push the rest".

**B. ⟨x, y⟩ (`TuckerTensorTrain.inner`)**

| depth | function | file:line | adds |
|---|---|---|---|
| 0 | `inner` | tucker_tensor_train.py:2406 | shape checks |
| 1 | `t3_inner_product` | t3_linalg.py:185 | squash, optional left-orthogonalization, then its own 4-einsum zipper loop (216-221) |
| 2 | `t3_left_orthogonalize` | t3_orthogonalization.py:76 | **forward**: composition of two calls |

The loop at 216-221 is `_tt_zipper_step` (tt_operations.py:161) applied to `(G_x ×₂ B_x B_yᵀ, G_y)`; see F1.

**C. Projection of a T3 onto the tangent space (`tv_project_t3_onto_tangent_space`)**

| depth | function | file:line | adds |
|---|---|---|---|
| 1 | `tv_project_t3_onto_tangent_space` | tv_operations.py:339 | **forward** (composition: gauge ∘ frame transpose) |
| 2 | `t3_linalg._inner_product_frame_transpose` (private, cross-module) | t3_linalg.py:697 | squash, rebasis, zippers, per-core variations; `d == 1` special case |
| 3 | `xmap(_inner_product_rebasis_step)` | t3_linalg.py:665 | 2 einsums |
| 3 | `tt_zipper_left_to_right` → `xscan(_tt_zipper_step)` | tt_operations.py:173 → :161 | scan → 1 einsum |
| 3 | `tt_zipper_right_to_left` → reverse + `tt_zipper_left_to_right` | tt_operations.py:195 | reverse trick |
| 3 | `xmap(_inner_product_variations_step)` | t3_linalg.py:678 | 5 einsums |
| 2 | `tv_orthogonal_gauge_projection` | tv_operations.py:89 | 2 einsums per core |

Mathematically clean; the depth mirrors the structure (sweep → per-core step).

**D. Frame consistency check (`fv_frame_consistency_residual`, run in safe mode by optimizers and `T3Frame`)**

| depth | function | file:line | adds |
|---|---|---|---|
| 1 | `fv_frame_consistency_residual` | fv_operations.py:437 | non-finite guard, nan mask |
| 2 | `_zero_stack_elements_that_are_not_finite` | :336 | zero out non-finite stack elements |
| 2 | `_per_stack_element_if_the_svd_fails(_frame_residual_of, …)` | :368 | try/except LinAlgError, retry per element |
| 3 | `_frame_residual_of` | :392 | the actual algorithm (7 lines) |
| 4 | `_tucker_down_factors`, `_tt_absorb_down_factors`, `_tt_left_orthogonal_form` | :237, :254, :263 | SVD of Tucker cores; one einsum; sum tails + `tt_left_orthogonalize` |
| 4 | `_tt_difference_norm` → `_tt_core_direct_sum`, `_tt_left_orthogonal_form`, `_tt_left_orthogonal_norm` → `_largest_magnitude` | :318 … :275 | block-diagonal cores; overflow-safe norm |
| 4 | `_relative_residual` | :357 | divide, nan where not finite |
| 5+ | `tt_left_orthogonalize` → scan → `left_svd_pair` → `left_svd` → `truncated_svd` | | |

Ten private helpers for "‖T(D,L) − T(D,R)‖ / max(1, ‖T(D,R)‖)"; see F5.

**E. Retraction (`tv_retract`)**: `tv_retract` (tv:855) → `tv_to_t3(include_shift=True)` (tv:205, the
block embedding — the mathematics) → `t3svd` (stack A). Two levels plus stack A. Clean.

---

## 3. Findings

### Summary

| id | cat | one line | rough size | conf |
|---|---|---|---|---|
| F1 | 1 | The inner-product sweep (rebasis, zippers, one-hole environments) is written three times: `t3_inner_product`, `_inner_product_frame_transpose`, `t3_precompute_inner_product_sweep` | ~45 code lines, 2 private steps | high (equivalence read), medium (effort) |
| F2 | 1 | `compute_minimal_ranks` has a separate unshared branch that equals the shared branch on singleton groups (checked on 3,000 random structures) | ~12 lines; a principle for siblings | high |
| F3 | 2iii / needs discussion | Two T3-SVD algorithms (interlaced unshared sweep, two-phase grouped) kept side by side; the dispatch is described as "bit-identical"; mirrored in `compute_raw_sweep_ranks` and the uniform twin | ~20 lines here, more in `ut3_svd` | medium |
| F4 | 1 (flag family) | A uniform pad-safe sweep lives inside the ragged `t3_orthogonal_representations` (`uniform_masks=`) and `tt_left/right_orthogonalize` (`pad_masks=`), one caller; its rank recurrence duplicates `ranks.compute_orthogonal_representation_ranks`, which the caller then also calls | ~45 lines move or vanish | high |
| F5 | other (robustness) / 2ii-spirit | The consistency residuals carry nan/inf/LinAlgError/overflow guards and import-cycle twins: 10 private helpers, ~95 code lines, ~230 test lines for the guards | ~50 code lines, ~230 test lines | high (read), judgement |
| F6 | 3 | Dead code in `stacking`: `tree_zip`, `sum_leafs_along_axes`, `basic_uniform_stack/unstack`; `trees_have_same_structure` only feeds `apply_func_to_leaf_subtrees`; a commented-out `t3_sum_stack` | ~25 code, ~100 doc lines | high |
| F7 | 1 / 4 | `stacking.stack/unstack` are general multi-axis tree routines with a template/path/collect implementation; most callers need "stack a list along leading axes"; two layers of forwarders (`basic_ragged_*`, `t3_stack/unstack`) compute the axes | ~40 lines | medium |
| F8 | 2iii | Rank functions accept `use_jax` (one "for compatibility and ignored") and two input forms (int tuples or `(d,)+C` arrays), with conversion code in each | ~25 lines | high |
| F9 | 1 / 3 | Five single-edge SVD step wrappers (`t3_down_svd_tucker_core`, `t3_{left,right,up,down}_svd_tt_core`) are tuple bookkeeping around `linalg.*_svd_pair`; plus `t3_left/right_orthogonalize` 3-line compositions | ~90 code lines | medium |
| F10 | 3 / 1 | Three truncating Hadamard methods; the per-site Tucker merge is written twice (`t3m_inplace_fused` and `_t3m_contract_pair`); `swap` + helpers + `oversample` is ~95 code lines for a niche regime | 15–95 lines | high (dup), judgement (keep swap) |
| F11 | 3 | `dense_tucker_svd` and `dense_ttsvd` have no caller outside their own doctests and docs | 39 code + 151 doc lines | high |
| F12 | 1 | "Cores from a tuple of shapes" constructors written twice: `t3_zeros/t3_corewise_randn/t3_from_vector` and `fv_variations_zeros/randn/from_vector` | ~30 lines | high |
| F13 | 1 | Small duplicates and dead branches: `t3_to_tensor_train` = ragged `t3_absorb_tucker_into_tt`; `t3_squash_tails` forwarder; `fv_to_t3` uniform branch unused; `t3_orthogonality_residual` vs `fv_frame_orthogonality_residual` grams | ~35 lines | high/medium |
| F14 | 4 / design | Boundary bonds > 1 ("tails") are allowed everywhere so that `+` can be a pure core concatenation; this costs `tt_squash_tails` at 29 sites, two `squash_tails=` flags, tail handling in residuals, a uniform squash twin | wide, ~60 lines + a glossary term | medium |
| F15 | 1 | `d == 1` special cases forced by the zipper not accepting an empty chain (3 sites in this lane) | ~15 lines | high |
| F16 | 3 / judgement | `compute_continuation_ranks`: the paper's rule plus `max_grow` (greedy helper), `kappa_guard`, a uniform-bump fallback and sharing: 87 code lines over 3 functions | judgement | medium |
| F17 | 1 | `t3_rank_adjustment_sweep` writes both directions explicitly (unshared) but uses reversal (shared) | ~8 lines | high |
| F18 | 1 | Defensive `.copy()` of every core in `t3_scale`, `t3_sum_stack`, `fv_frame_reverse`, `t3_from_vector` | ~8 lines | high |
| F19 | 2iii | History in docstrings and comments ("Until 2026-08-22", "bit-identical", "for compatibility") | doc-only | high |

### F1. The inner-product sweep exists three times

- *Where*: `t3_linalg.t3_inner_product` loop (t3_linalg.py:215-226); `_inner_product_frame_transpose`
  with `_inner_product_rebasis_step` and `_inner_product_variations_step` (t3_linalg.py:665-751);
  `t3_precompute_inner_product_sweep` (t3_linalg.py:797-854).
- *What is there*: with `zB_i = B_z,i B_iᵀ`, `G2_i = G_z,i ×₂ zB_i`, `ZL/ZR` the zippers of `G2` against the
  TT chain, and `env_i = ZL_i G_z,i ZR_i`:
  - `t3_inner_product` (orthogonalization off) is `1ᵀ Z_d 1` for the zipper of `G_x ×₂ (B_x B_yᵀ)` against `G_y`:
    its loop `tmp_ab = Bx Byᵀ; tmp_sbt = Gx ×₂ tmp_ab; M ← Σ M Gx' Gy` (216-221) is `_tt_zipper_step`
    (tt_operations.py:169) written out.
  - `_inner_product_frame_transpose(frame=(B,G,G,G), z)` computes `G_other2 = G_z ×₂ (B_z Dᵀ)` (rebasis =
    `G2`), the two zippers, `env = einsum('ax,aib,by->xiy', ZL, G_z, ZR)`, then `H = env ×₂ zB`,
    `V = ⟨env, U⟩ᵀ B_z`.
  - `t3_precompute_inner_product_sweep(z, (B,G))` computes `zB, G2, ZL, ZR, env` by `contract`, the same
    quantities, and its docstring says so ("These are exactly the intermediates of the gradient", 818-820).
- *Why it may be more than is needed*: one mathematical object (the sweep of ⟨z, ·⟩ against a frame) has
  three implementations in two styles (einsum + `xmap` step bodies; `contract`, polymorphic over
  ragged/uniform). The gradient `t3_inner_product_corewise_transpose` (1 line) goes through the einsum path,
  the Hessian through the `contract` path, so the gradient and the Hessian's "un-dotted" terms are not the
  same code.
- *Options*: (a) one function `sweep(z, frame) -> (zB, G2, ZL, ZR, env)` taking the four frame chains
  `(D, U, L, R)` (zippers use `L` and `R`; the corewise frame passes `G` for both); the projection and the
  gradient read `H_i = env_i ×₂ zB_i`, `V_i = ⟨env_i, U_i⟩ᵀ B_z,i` off it; the Hessian keeps its
  `from_sweep` form. (b) Minimal: `t3_inner_product` calls `tt_zipper_left_to_right` on the rebased chain
  (removes 8 lines).
- *What would be lost, and the risk*: nothing mathematically. The frame transpose is cross-module private
  (`tv_operations` calls `t3_linalg._inner_product_frame_transpose`, tv:367); unifying fixes that too. The
  polymorphic (uniform) branch of the precompute must survive; the einsum path is ragged-only. Callers:
  frame transpose 1 lib (tv) + 1 own; precompute 4 lib (geometry, ut3_linalg), 3 test refs; gradient 3 lib, 8 test refs.
- *Size*: ~40–45 code lines and two private step functions.

### F2. Unshared minimal ranks are the singleton case of shared minimal ranks

- *Where*: `ranks.compute_minimal_ranks` ranks.py:142-166 (two branches).
- *What is there*: `if groups is None:` runs `n = min(n, rL*rR); rR = min(rR, rL*n)`; else the group branch
  runs `ceiling = Σ_{j∈g} min(N_g, rL_j rR_j)`, `n_g = min(n, N_g, ceiling)`, `r_{i+1} = min(r_{i+1}, r_i n_g)`.
  For a singleton group the ceiling is `min(N, rL rR)` and the two branches coincide. Checked numerically:
  3,000 random `(shape, tucker_ranks, tt_ranks)` with `d ≤ 5`, forcing the grouped branch with singleton
  groups (monkeypatching `sharing.nontrivial_groups`): 0 mismatches.
- *Why it may be more than is needed*: two code paths for one formula; the sharing dispatch preamble
  (96-101, plus the "trivial partition → unshared" special case) exists to choose between them.
- *Options*: when `sharing is None`, use the singleton partition and run the one loop. Siblings already done
  this way: `compute_manifold_dim` (ranks.py:717-724). Siblings that can follow: `frame_has_minimal_ranks`,
  `compute_continuation_ranks` (its `groups is None` branches at 501-507), `_grow_capped_edges`.
  **Not** siblings: `t3svd` and `compute_raw_sweep_ranks`, whose grouped variant is a different algorithm (F3).
- *Risk*: none found; 29 test refs to `compute_minimal_ranks`.
- *Size*: ~12 lines here; ~10 more in siblings.
- *Question for Nick*: is "unshared = the singleton partition" a principle you want applied wherever the
  grouped formula reduces to the unshared one?

### F3. Two T3-SVD algorithms

- *Where*: `t3svd` (t3_svd.py:86-127) and `_t3svd_shared` (147-285); `compute_raw_sweep_ranks` (ranks.py:587-604)
  predicts the ranks of both; `t3_rank_adjustment_sweep` routes sharing through `_t3svd_shared`.
- *What is there*: unshared: one interlaced sweep (Tucker step then bond step, per site). Grouped: TT-round
  first, a lossless right sweep to collect all centers, all Tucker truncations at once, a lossless left sweep
  to restore left-orthogonality. A partition of singletons falls through to the unshared sweep, commented
  "(bit-identical)" (t3_svd.py:75, 98, 340). The docstring states that "under truncation, shared and unshared
  results differ even on exactly-shared input".
- *Why it may be more than is needed*: both are legitimate algorithms (the paper's Algorithm 10; Molozhavenko
  & Rakhuba Algorithm 1), so this is not a bitwise artifact. But the library carries two of everything
  downstream: two rank recurrences, two uniform supercore routines (`ut3svd_supercores`,
  `_ut3svd_shared_supercores`), two code paths in rank adjustment.
- *Options*: (a) keep both (they differ in quality and cost; interlaced is cheaper). (b) One algorithm: the
  two-phase one with singleton groups for unshared modes. Cost: two extra lossless sweeps; the unshared
  output changes (different, still quasi-optimal truncation; possibly different ranks under hard caps).
- *Risk*: changes the result of every retraction; 159 test refs to `t3svd`. Not determined: how much the
  extra two sweeps cost relative to the truncating sweep, and quality differences.
- *Question for Nick*: when a generalization (sharing) needs a different algorithm, do we keep the specialized
  algorithm for the common case, or run the general one everywhere?

### F4. A uniform pad-safe sweep inside the ragged orthogonal representation

- *Where*: `fv_conversions.t3_orthogonal_representations` (fv_conversions.py:137-140, 176-263): every step
  has `if uniform_masks is None: … else: …`; `tt_orthogonalization.tt_left_orthogonalize(pad_masks=)` and
  `_tt_left_step_pad_safe` (tt_orthogonalization.py:36-55, 65-67, 82-89), `tt_right_orthogonalize(pad_masks=)`.
- *What is there*: with `uniform_masks` the sweep uses `pad_safe_svd` and recomputes the four store-rank
  recurrences inline (fv_conversions.py:206-215):
  ```python
  down_r = np.minimum(tkm_u.sum(axis=-1), shape_col)
  for i in range(d_u - 1):  left_r[i + 1] = np.minimum(left_r[i] * down_r[i], bond_r[i + 1])
  for i in range(d_u - 1, 0, -1):  right_r[i] = np.minimum(left_r[i], down_r[i] * right_r[i + 1])
  up_r = np.minimum(down_r, left_r[:-1] * right_r[1:])
  ```
  which is `ranks.compute_orthogonal_representation_ranks` (ranks.py:663-674). The only caller with
  `uniform_masks`, `ufv_conversions.ut3_orthogonal_representations` (ufv_conversions.py:107-112), then calls
  `compute_orthogonal_representation_ranks` itself.
- *Why it may be more than is needed*: the ragged function is a 15-line composition of four sweeps
  (Algorithm 11). The uniform branch, one caller, triples it and makes the ragged module import
  `ut3_orthogonalization`. Same flag pattern in the TT sweep.
- *Options*: move the pad-safe composition to `ufv_conversions` (it already owns the masks), compute the
  store ranks once with the `ranks` function and pass them in; `t3_orthogonal_representations` keeps its
  polymorphic plain path (still used by uniform callers without masks? — none found; then it becomes
  ragged-only). Whether `pad_safe_svd` itself is needed is the uniform lane's question.
- *Risk*: none mathematically; the uniform layer's tests (pad-safe frames) exercise it.
- *Size*: ~45 lines leave this lane; ~10 vanish (the duplicated recurrence).

### F5. Robustness machinery in the consistency residuals

- *Where*: fv_operations.py:232-435 (`_tucker_down_factors`, `_tt_absorb_down_factors`,
  `_tt_left_orthogonal_form`, `_largest_magnitude`, `_tt_left_orthogonal_norm`, `_tt_core_direct_sum`,
  `_tt_difference_norm`, `_zero_stack_elements_that_are_not_finite`, `_relative_residual`,
  `_per_stack_element_if_the_svd_fails`, `_frame_residual_of`, `_centers_residual_of`), the two public
  checkers (437-592). Tests: tests/backend/test_frame_consistency.py (809 lines; classes
  `TestNormsThatDoNotOverflow` 363-443 and `TestCheckersNotGuarantees` 636-786 test the guards and patch
  private helpers).
- *What is there*: the mathematics is ‖T(D,L) − T(D,R)‖ / max(1, ‖T(D,R)‖), computed without a dense
  tensor, with both terms put in the same gauge first for accuracy (the docstring's argument at 326-331 is
  sound: this part earns its keep). Around it: non-finite stack elements are zeroed and reported as nan;
  numpy `LinAlgError` triggers a per-element retry; norms are scaled by the largest magnitude to avoid
  float32 overflow; four helpers duplicate code in `t3_linalg`/`geometry` because of the import cycle
  (`t3_linalg → ranks → sharing → fv_operations`).
- *Why it may be more than is needed*: these are safe-mode checks on frames the library built. Nick's
  principle for padding — the caller supplies finite inputs, undefined behaviour otherwise — would remove the
  nan/inf/LinAlgError paths. The twins exist only because of an import cycle whose cause is that `ranks`
  imports `sharing` for two small helpers and `t3_linalg` imports `ranks` for `normalize_max_ranks`.
- *Options*: (a) drop `_zero_stack_elements_that_are_not_finite`, `_per_stack_element_if_the_svd_fails`,
  the nan branch of `_relative_residual` and `_largest_magnitude` scaling: the checker becomes
  `relative(_tt_difference_norm(...), norm)`; (b) break the cycle (move `validate_sharing`/`nontrivial_groups`
  to a leaf module) and write the residual as
  `t3_norm(t3_add(left_orth(D,L), −left_orth(D,R))) / max(1, t3_norm(...))` with existing functions.
- *What would be lost*: a checker that returns nan instead of raising on non-finite or overflowing cores
  (float32 norms > 1.8e19). Callers: optimizers, `T3Frame`, `ufv_operations`, `padded_frames`, geometry.
- *Size*: ~50 code lines, ~230 test lines.
- *Question for Nick*: does "the caller is responsible for finite inputs" extend from padding to the
  safe-mode checkers (they may raise or return garbage on non-finite cores)?

### F6. Dead code in `stacking`

- *Where / evidence*:
  - `tree_zip` (stacking.py:507): 0 library calls (the 4 library hits are docstrings saying "Not a
    `tree_zip`", tv_operations.py:671, 726; utv_operations.py:76, 134); 1 test (test_structural_guards.py:30-37).
  - `sum_leafs_along_axes` (:417): its only caller is commented out (t3_operations.py:237-244).
  - `basic_uniform_unstack`, `basic_uniform_stack` (:476, :490): 0 callers anywhere.
  - `trees_have_same_structure` (:59, 8 code / 55 doc lines): called only by `apply_func_to_leaf_subtrees`.
    That function has 33 library calls, about half with `leaf_structure=None`, where it is a leaf map.
- *Options*: delete the four dead functions and the commented block; consider replacing
  `apply_func_to_leaf_subtrees(tree, f, None)` by a 3-line leaf map.
- *Size*: ~25 code lines, ~100 docstring lines, one small test.

### F7. `stacking.stack/unstack` and their forwarders

- *Where*: `stack` (stacking.py:155, 26 code / 80 doc), `unstack` (:286, 23 / 95), `basic_ragged_stack/unstack`
  (:446-473), `t3_operations.t3_stack/t3_unstack` (t3_operations.py:213-234), `tv_*_stack` (tv:693-753 with 3
  private helpers).
- *What is there*: "tree of objects ↔ one object with stack axes": `stack` finds a template leaf, walks paths,
  collects slices into nested lists and calls `xnp.array`, then `moveaxis`. `basic_ragged_stack` and
  `t3_stack` both compute `axes = range(tree_depth(xx) - 2)` and call `stack`.
- *Why it may be more than is needed*: the arbitrary-axes generality is used by the uniform twins (axis 1+)
  and `tv_stack_frame_stack` (interior axes); the implementation could be a recursive leafwise `np.stack`.
  The forwarders differ only in how many tree levels are stack levels.
- *Options*: keep `stack`/`unstack` (the concept — an array of objects as one object with leading axes — is
  mathematically plain: it is "array of T3s"); drop `basic_ragged_*` and call `stack(xx, range(k))` at the
  6+4 sites; simplify the body.
- *Risk*: low; `stack` has 2 direct test refs, lots of indirect coverage through frontends.
- *Size*: ~20–40 lines. Nomenclature: three meanings of "stack" (glossary line 167) — this is meaning (2).

### F8. `use_jax` and two input forms in rank functions

- *Where*: `compute_minimal_ranks(use_jax=)` (ranks.py:64, 103-110, 168-173), `compute_raw_sweep_ranks(use_jax=)`
  (:532, 558-564, 606-608), `compute_orthogonal_representation_ranks(use_jax=)` (:621; "accepted for
  compatibility and ignored", :652), `oversampled_ranks` (two full input-validation paths, :251-283).
- *What is there*: ranks are host structure (the uniform callers pass `use_jax=False` or rely on the
  default; no caller passes `True`). Each function also accepts a Python int tuple *or* a `(d,)+C` int array
  and converts back to the input form.
- *Options*: numpy only; one form (always `np.asarray`, return arrays; frontends call `tuple(int(...))`), or
  keep both forms but via one shared wrapper.
- *Size*: ~25 lines; the `oversampled_ranks` body goes from 34 to ~8 code lines.

### F9. Single-edge SVD step wrappers and orthogonalization compositions

- *Where*: t3_orthogonalization.py:181-364 — `t3_down_svd_tucker_core` (12 code), `t3_left_svd_tt_core` (20),
  `t3_right_svd_tt_core` (20), `t3_down_svd_tt_core` (13), `t3_up_svd_tt_core` (11); `t3_left_orthogonalize`,
  `t3_right_orthogonalize` (3 each, :76-99).
- *What is there*: each step is `linalg.<dir>_svd_pair(G_i, G_{i±1} or B_i)` plus "copy the tuple, replace
  two entries". `t3_left_svd_tt_core`/`t3_right_svd_tt_core` add a boundary branch (last/first core) only
  reachable from the frontend methods. A typo-level double assignment at :294.
  `t3_right_orthogonalize` has no library caller (2 test refs).
- *Why*: these exist to back frontend methods (`TuckerTensorTrain.down_svd_tucker_core` etc.,
  tucker_tensor_train.py:2897-3104) and `t3svd`. In `t3svd` they add a fourth/fifth level of call depth
  (stack A).
- *Options*: (a) keep as is; (b) keep the frontend surface but have `t3svd` call `linalg` pairs directly on
  lists (its loop becomes the mathematics in ~10 lines); (c) API question: are the single-edge SVD steps
  needed as public methods at all?
- *Size*: up to ~90 code lines; tests: each has 1 test ref.
- *Question for Nick*: should single gauge steps (one edge SVD) be public API, or are the sweeps
  (orthogonalize, t3svd, relative-to-core) the right public level?

### F10. Three truncating Hadamard methods

- *Where*: `t3m_form_then_round` (t3_linalg.py:296, 6 code), `t3m_inplace_fused` (:325, 49), `t3m_swap` (:514, 44)
  with `_t3m_swap_pair`, `_t3m_contract_pair`, `_t3m_move_center` (:417-511, 49) and `oversample`.
- *Duplicate*: the per-site Tucker merge — Khatri–Rao factor `W`, lossless SVD, fold `U·s` into the site,
  truncated SVD over the Tucker leg — is t3_linalg.py:385-401 in `t3m_inplace_fused` and :476-488 in
  `_t3m_contract_pair`.
- *Options*: extract one helper for the merge (~12 lines saved, high confidence). Separately: is `swap`
  (for TT bonds `r ≫ d`, ~95 lines + `oversample` + cleanup branch) worth carrying? Callers: frontend
  dispatch only (tucker_tensor_train.py:2219-2234); tests/test_t3m.py and an example mention it.
- *Question for Nick*: keep `swap` (and `oversample`)?

### F11. Unused dense SVD references

- *Where*: `dense_tucker_svd` (t3_svd.py:434, 18 code / 74 doc), `dense_ttsvd` (:545, 21 / 77). 0 library
  calls, 0 test calls; only their own doctests and docs mentions. `dense_t3svd` is used (frontend
  `t3svd_dense`, examples) — keep.
- *Options*: remove, or move to `reference/` if wanted as oracles. They also take `min_ranks`, which
  `dense_t3svd` does not.

### F12. Two families of "cores from shapes" constructors

- *Where*: t3_constructors.py:20-95 (`t3_zeros`, `t3_corewise_randn`), t3_conversions.py:89-136
  (`t3_to_vector`, `t3_from_vector`); fv_operations.py:72-138 (`fv_variations_from_vector`,
  `fv_variations_zeros`, `fv_variations_randn`). The comment at fv_operations.py:54-59 explains why they
  were not shared: the T3 ones derive shapes from ranks.
- *Options*: one corewise trio `zeros(shapes, stack)`, `randn(shapes, stack)`, `from_vector(flat, shapes,
  stack)` over a tuple-of-tuples of shapes; T3 callers pass `t3_core_shapes(...)`, frame callers
  `fv_variation_shapes(frame)`. `t3_to_vector` is a corewise flatten.
- *Size*: ~30 lines.

### F13. Small duplicates and dead branches

- `t3_to_tensor_train` (t3_conversions.py:139-153) is the ragged branch of `t3_absorb_tucker_into_tt`
  (t3_operations.py:89), same einsum. Keep one.
- `t3_squash_tails` (t3_operations.py:92, 2 code) forwards to `tt_squash_tails`; 1 caller (frontend).
- `fv_to_t3`'s uniform branch (fv_conversions.py:99-101, 107-109, 115-117): no uniform caller found
  (callers: `tv_to_dense`, frontend `fv_to_t3`, both ragged). Medium confidence.
- `t3_orthogonality_residual(x, side)` (t3_orthogonalization.py:34) and `fv_frame_orthogonality_residual`
  (fv_operations.py:191) compute the same Tucker and left/right TT grams.
- `tucker_change_core_shapes` docstring says "TT cores" (t3_operations.py:184) — stale.

### F14. Boundary bonds above 1 ("tails")

- *Where*: `t3_add` (t3_linalg.py:77-87) concatenates *every* core block-diagonally, so the sum has
  `r0 = r0x + r0y`, `rd = rdx + rdy`, and the sum is realized by contracting the ends with ones; same in
  `t3_sum_stack` (:162). Consumers then squash: `tt_squash_tails` is called at 29 sites in 9 library modules;
  `squash_tails=` flags on `t3_to_dense`, `t3_to_dense_chain`, `t3_orthogonal_representations`;
  `_tt_squash_tails_uniform` (21 lines); tail-summing in `_tt_left_orthogonal_form` (fv_operations.py:270-271);
  rank recurrences set boundary bonds to 1 "because the sweep squashes" (ranks.py:649, 582-583);
  `oversampled_ranks` docstring on unsquashed boundaries; glossary terms "boundary bonds (also: tails)" and
  "squash tails".
- *Why it may be more than is needed*: the standard TT sum builds the first core as `[G0x, G0y]` (concat
  on the right bond) and the last as `[Gdx; Gdy]` (concat on the left bond), giving `r0 = rd = 1` directly.
  If every T3 had `r0 = rd = 1` as an invariant, the squash calls and flags go.
- *Options*: (a) keep; (b) make the producers (`t3_add`, `t3_sum_stack`, `tv_to_t3`?) emit unit boundary
  bonds, keep `squash_tails` only at construction from user data. (c) Also forbid `r0, rd > 1` in the
  frontend constructor.
- *Risk*: wide reach (frontend, uniform layer, tests that build tails deliberately, e.g.
  test_frame_variations_format.py:553-566). I did not survey the frontend or uniform users.
- *Question for Nick*: is a boundary bond > 1 a feature users need, or an artifact of how `+` was written?

### F15. `d == 1` special cases from the zipper

- *Where*: t3_linalg.py:737-742 (`_inner_product_frame_transpose`), :842-845 (precompute), :971-974
  (Hessian from sweep); also tt_orthogonalization.py:90-104 and tt_operations.py:115-118 (uniform `d = 1`).
- *What*: `tt_zipper_left_to_right(G[:-1], …)` on an empty chain cannot read the boundary bond sizes, so
  callers build the ones matrix themselves. Passing the boundary shapes (or the initial `Z0`) to the zipper
  removes the three branches in `t3_linalg`. ~15 lines.

### F16. Rank continuation options

- *Where*: `compute_continuation_ranks` (ranks.py:366, 51 code / 75 doc), `_grow_capped_edges` (:321, 23),
  `_edge_condition_number` (:286, 10), `edge_condition_numbers` (:301, 3).
- *What*: the paper's rule (grow edges with κ_i < κ_max/τ, then useless-rank removal) is ~10 lines; added are
  `kappa_guard`, `max_grow` with a greedy helper that trial-reduces each candidate, an un-capped uniform-bump
  fallback, and sharing (spectrum equality check, group candidates). Callers: frontend
  `continuation_ranks` (1); `max_grow` in 1 howdoi example and 2 tests; `kappa_guard` not set by any example.
- *Question for Nick*: which of `max_grow`, `kappa_guard`, and the fallback are part of the method you want
  to offer? (Judgement; I make no recommendation on the numerics.)

### F17. `t3_rank_adjustment_sweep` directions

- t3_svd.py:347-358 writes the right-to-left and left-to-right loops; the shared branch (:334-338) does
  right-to-left by reversing the T3. Use reversal in both; ~8 lines. High confidence.

### F18. Defensive copies

- `t3_scale` copies every core and scales the last Tucker core (t3_linalg.py:177-180); `t3_sum_stack` returns
  copies when nothing is summed (:133); `fv_frame_reverse` copies D (fv_operations.py:185); `t3_from_vector`
  `.copy()` per core (t3_conversions.py:125, 132). Arrays are treated as immutable elsewhere; `t3_scale`
  becomes `(B[:-1] + (B[-1]*s,), G)`. ~8 lines.

### F19. History in docstrings and comments

- "Until 2026-08-22 this ran the paper's right-then-left order…" (ranks.py:649-651); "Until 2026-08-22 this
  was the absolute `max|D Vᵀ|`…" (tv_operations.py:778-780); "(bit-identical)" (t3_svd.py:75, 98, 340);
  "(`use_jax` is accepted for compatibility and ignored)" (ranks.py:652); "every frontend stack() used to
  fail inside jit" (stacking.py:268). Code is current; the text belongs in release notes. Doc-only.

### Smaller notes, not counted as findings

- Backend dispatch boilerplate takes four forms (`any([is_jax_ndarray(c) for …])`, `tree_contains_jax`,
  `is_jax_ndarray(G0) or …`, plus unused `xmap, xscan` unpacking and `is_uniform = False` lines), e.g.
  t3_orthogonalization.py:136-138, 227-229, 269-271. Cosmetic.
- `tv_corewise_lift(_transpose)` take `frame` only to check mode counts (tv:532-533, 604-605).
- `t3svd` computes a full `right_svd` of `G0` and `left_svd` of `Gf` only to report the boundary spectra
  (which equal ‖x‖ when bonds are 1) (t3_svd.py:108-109, 123-124).
- Shape-validation volume in this lane is small (`valid` column ≈ 1–3 per public function, mostly length
  checks); the larger checks are in `oversampled_ranks` (9) and `compute_minimal_ranks` (5).

---

## Function tables

Columns: line, code lines, mathematics in one line, callers (other library modules / tests / examples+docs
refs; "own" = refs inside the defining module), tentative recommendation.

### t3_constructors.py

| function | line | code | computes | callers lib/tests/ex+docs | rec |
|---|---|---|---|---|---|
| t3_zeros | 20 | 5 | the zero T3 with given ranks | 2/0/4 | merge with F12 trio |
| t3_ones | 43 | 5 | rank-1 T3 of the all-ones tensor | 2/0/4 | keep |
| t3_corewise_randn | 64 | 14 | T3 with i.i.d. Gaussian cores | 62/18/40 | merge with F12 trio |

### t3_conversions.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| t3_to_dense | 27 | 3 | Φ(B,G) as a dense array (after broadcasting core stacks) | 13/32/192 | keep |
| t3_to_dense_chain | 42 | 19 | chain contraction of Tucker-absorbed cores (ragged or uniform) | 2/0/0 | keep (polymorphic core) |
| t3_to_vector | 89 | 7 | concatenation of all core entries | 2/5/23 | merge (F12, corewise flatten) |
| t3_from_vector | 105 | 17 | inverse of the above | 2/0/15 | merge (F12) |
| t3_to_tensor_train | 139 | 6 | TT cores `G ×₂ B` | 1/0/19 | merge with `t3_absorb_tucker_into_tt` (F13) |
| t3_from_tensor_train | 156 | 8 | T3 with identity Tucker factors | 1/0/25 | keep |
| t3_from_canonical | 176 | 11 | CP → T3 (superdiagonal TT cores) | 4/0/12 | keep |

### t3_operations.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| t3_broadcast_to_common_stack | 38 | 8 | broadcast all cores to the common stack | 3/0/4 | keep |
| t3_absorb_tucker_into_tt | 63 | 6 | `G_i ×₂ B_i` per core (ragged or uniform) | 4/0/6 | keep |
| t3_squash_tails | 92 | 2 | forward to `tt_squash_tails` | 1/0/13 | inline into frontend (F13) |
| t3_segment | 111 | 16 | cores `start:stop` | 1/0/9 | keep (frontend method) |
| t3_concatenate | 145 | 18 | concatenate segments (recursive pairwise) | 1/0/7 | keep; loop not recursion |
| tucker_change_core_shapes | 179 | 18 | zero-pad / truncate Tucker cores | 2/0/12 | keep (fix docstring) |
| t3_stack | 213 | 4 | forward to `stacking.stack` with leading axes | 1/0/9 | inline (F7) |
| t3_unstack | 225 | 4 | forward to `stacking.unstack` | 1/0/4 | inline (F7) |
| t3_core_shapes | 247 | 8 | core shapes from ranks | 4/0/13 | keep |
| t3_sum | 270 | 34 | contract chosen modes with the ones vector | 2/1/17 | keep |
| t3_absorb_weights | 326 | 12 | diagonal edge weights into cores | 13/13/35 | keep |
| t3_weights_consistent | 364 | 15 | shape predicate for weights | 2/0/4 | keep (validator arc) |
| t3_concatenate_weights | 387 | 5 | weights of `x+y` (concat) | 2/0/4 | keep |
| t3_kronecker_weights | 403 | 8 | weights of `x⊙y` (Kronecker) | 2/0/4 | keep; dup of `fv_kronecker_weights` body |

### t3_linalg.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| t3_add | 52 | 22 | `x + y` (block-diagonal cores, tails) | 2/1/34 | keep; see F14 |
| t3_sum_stack | 92 | 43 | Σ over stack axes of the represented tensors | 2/3/4 | keep |
| t3_scale | 166 | 5 | `s·x` | 2/0/9 | keep, drop copies (F18) |
| t3_inner_product | 185 | 27 | ⟨x, y⟩ | 4/2/14 | keep; use the zipper (F1) |
| t3_norm | 230 | 10 | ‖x‖ | 5/0/20 | keep |
| t3_mult | 251 | 25 | exact `x⊙y` (Khatri–Rao) | 1/0/10 | keep |
| t3m_form_then_round | 296 | 6 | `t3svd(t3_mult)` | 1/0/1 | keep |
| t3m_inplace_fused | 325 | 49 | truncated `x⊙y`, fused sweep | 1/0/5 | keep; share site helper (F10) |
| _t3m_swap_pair | 417 | 18 | swap two chain legs via truncated SVD | own 1 | with swap (F10) |
| _t3m_contract_pair | 453 | 22 | merge a same-mode pair (Tucker Khatri–Rao + truncation) | own 1 | share with fused (F10) |
| _t3m_move_center | 492 | 9 | move the gauge center | own 1 | with swap |
| t3m_swap | 514 | 44 | truncated `x⊙y`, swap method | 1/0/2 | needs discussion (F10) |
| t3_plus_scalar | 609 | 7 | `x + s·1` | 2/1/4 | keep |
| t3_weighted_norm | 636 | 1 | ‖absorb(x, w)‖ | 7/9/31 | keep (one-liner; weights lane) |
| t3_weighted_inner | 647 | 3 | ⟨absorb(A), absorb(B)⟩ | 8/5/12 | keep |
| _inner_product_rebasis_step | 665 | 5 | `G_z ×₂ (B_z Dᵀ)` | own 1 | merge (F1) |
| _inner_product_variations_step | 678 | 8 | one-hole env → (H_i, V_i) | own 1 | merge (F1) |
| _inner_product_frame_transpose | 697 | 21 | `Eᵀ z` at a frame | 1/0/0 | merge with precompute (F1) |
| t3_inner_product_corewise_transpose | 754 | 1 | ∇_θ ⟨z, Φ(θ)⟩ | 3/8/4 | keep |
| t3_precompute_inner_product_sweep | 797 | 25 | (zB, G2, ZL, ZR, env) for (z, θ) | 4/3/3 | keep as the one sweep (F1) |
| t3_inner_product_corewise_hessian | 857 | 2 | ∇²_θ ⟨z, Φ(θ)⟩ [θ̂] | 2/12/3 | keep |
| t3_inner_product_corewise_hessian_from_sweep | 924 | 42 | the same from a precomputed sweep (product rule) | 5/3/1 | keep |

### t3_orthogonalization.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| t3_orthogonality_residual | 34 | 19 | max ‖gram − I‖ of D and L (or R) | 5/1/17 | merge with fv twin (F13) |
| t3_left_orthogonalize | 76 | 3 | Tucker down-orth + TT left-orth | 4/0/5 | keep (or inline, 2 lib callers) |
| t3_right_orthogonalize | 89 | 3 | Tucker down-orth + TT right-orth | 0/2/5 | remove or keep for symmetry |
| _up_orthogonalize_tt_cores_step | 102 | 11 | SVD of up matricization, remainder to B | own 1 | keep (map body) |
| t3_up_orthogonalize_tt_cores | 128 | 5 | map of the above | 2/2/4 | keep |
| _down_orthogonalize_tucker_cores_step | 144 | 8 | `B = R Q`, R into G | own+1 | keep |
| t3_down_orthogonalize_tucker_cores | 165 | 5 | map of the above | 6/1/4 | keep |
| t3_down_svd_tucker_core | 181 | 12 | one Tucker-edge SVD step | 2/1/4 | F9 |
| t3_left_svd_tt_core | 214 | 20 | one bond SVD, push right | 4/1/2 | F9 |
| t3_right_svd_tt_core | 256 | 20 | one bond SVD, push left | 2/1/2 | F9 |
| t3_down_svd_tt_core | 299 | 13 | SVD of up matricization, keep remainder in G, rotate B | 3/1/0 | F9 |
| t3_up_svd_tt_core | 336 | 11 | SVD of up matricization, remainder into B | 1/1/2 | F9 |
| t3_orthogonalize_relative_to_tucker_core | 367 | 17 | gauge with center at Tucker core i | 1/1/4 | keep |
| t3_orthogonalize_relative_to_tt_core | 399 | 12 | gauge with center at TT core i | 1/1/4 | keep |

### t3_svd.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| t3svd | 35 | 29 | T3-SVD (Alg. 10) + spectra | 126/159/380 | keep |
| _up_matricization | 130 | 2 | `(rL,n,rR) → (n, rL rR)` | own 2 | inline (one reshape) |
| _reversed_groups | 138 | 2 | partition under i ↦ d−1−i | own 1 | keep |
| _t3svd_shared | 147 | 57 | grouped two-phase T3-SVD | 2/0/1 | keep; F3 |
| t3_rank_adjustment_sweep | 288 | 34 | lossless one-direction rank reduction | 1/3/13 | keep; F17 |
| t3_share_tucker_factors | 362 | 22 | projection onto shared format | 1/6/7 | keep |
| dense_tucker_svd | 434 | 18 | HOSVD of a dense tensor | 0/0/10 | remove (F11) |
| dense_ttsvd | 545 | 21 | TT-SVD of a dense tensor | 0/0/15 | remove (F11) |
| dense_t3svd | 663 | 40 | T3-SVD of a dense tensor | 1/0/26 | keep |

### tt_operations.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| tt_reverse | 31 | 3 | reverse chain, swap bonds | 16/0/22 | keep |
| tt_squash_tails | 47 | 3 | dispatch ragged/uniform | 29/0/9 | keep; F14 |
| _tt_squash_tails_ragged | 66 | 10 | ones-contract boundary bonds | own 1 | keep |
| _tt_squash_tails_uniform | 90 | 21 | same on a supercore | own 1 | F14 |
| tt_change_core_shapes | 126 | 19 | zero-pad / truncate TT cores | 3/0/15 | keep |
| _tt_zipper_step | 161 | 4 | `Z ← Z A_i B_i` | own 1 | keep |
| tt_zipper_left_to_right | 173 | 7 | partial contractions of two chains | 4/1/9 | keep; F15 |
| tt_zipper_right_to_left | 195 | 2 | via reversal | 9/1/8 | keep |
| _tt_zipper_tangent_step | 205 | 5 | product rule step | own 1 | keep |
| tt_zipper_tangent_left_to_right | 220 | 12 | d/ds of the zipper | 2/3/7 | keep |
| tt_zipper_tangent_right_to_left | 282 | 5 | via reversal | 1/3/3 | keep |

### tt_orthogonalization.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| _tt_left_step | 25 | 3 | one left-SVD-pair step | own 2 | keep |
| _tt_left_step_pad_safe | 36 | 9 | pad-safe twin | own 1 | move to uniform (F4) |
| tt_left_orthogonalize | 58 | 31 | left-orthogonal chain (+ centers) | 14/1/13 | keep; drop `pad_masks` (F4) |
| tt_right_orthogonalize | 115 | 8 | via reversal | 20/3/7 | keep |

### fv_conversions.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| t3_corewise_frame | 30 | 2 | `(B,G,G,G)` | 11/17/10 | keep (names a convention) |
| fv_to_t3 | 44 | 30 | one single-core-replacement term | 13*/7/4 (*mostly docstrings; 2 real) | keep; drop uniform branch (F13) |
| t3_orthogonal_representations | 123 | 73 | Alg. 11: orthogonal frame + gauged variations | 91/181/70 | keep; move uniform branch (F4) |

### fv_operations.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| fv_variations_from_vector | 72 | 12 | flat → variation cores | 1/1/8 | merge (F12) |
| fv_variation_shapes | 96 | 6 | variation shapes from a frame | 6/21/29 | keep |
| fv_variations_zeros | 116 | 5 | zero variations | 2/2/5 | merge (F12) |
| fv_variations_randn | 129 | 4 | Gaussian variations | 5/14/23 | merge (F12) |
| fv_variations_unit | 141 | 9 | a coordinate unit vector | 1/1/4 | keep |
| fv_frame_reverse | 163 | 6 | reverse modes, swap L/R | 1/3/5 | keep |
| fv_frame_orthogonality_residual | 191 | 18 | max ‖gram − I‖ over D,U,L,R | 2/4/22 | keep; merge twin (F13) |
| _tucker_down_factors … _centers_residual_of (12 helpers) | 237–435 | 95 total | see F5 | own; 6 test refs | F5 |
| fv_frame_consistency_residual | 437 | 7 | ‖T(D,L)−T(D,R)‖ rel. | 5/37/0 | keep, simplify (F5) |
| fv_centers_consistency_residual | 509 | 11 | max over sites of center mismatch | 5/43/0 | keep, simplify (F5) |
| _identity_prefix | 601 | 4 | `[I 0]` | own 3 | keep |
| _haar_rows | 613 | 3 | seeded Haar rows | 2/2/1 | keep |
| fv_zero_point_frame | 627 | 44 | canonical frame at X = 0 | 7/14/8 | keep (validation ~15 of 44 lines) |
| fv_center_factors | 775 | 9 | `H_i, S_iᵀ, T_i` by zippers | 2/8/4 | keep |
| LiftFactors (class) | 850 | – | per-frame damped pinvs | – | keep |
| fv_lift_factors | 884 | 13 | damped pinvs of `S_iᵀ, T_i` | 15/38/7 | keep |
| fv_absorb_weights | 970 | 7 | metric weights into variations | 7/3/18 | keep |
| fv_weights_consistent | 998 | 15 | shape predicate | 3/0/8 | keep (validator arc) |
| fv_concatenate_weights | 1036 | 3 | concat 4 families | 1/0/2 | keep |
| fv_kronecker_weights | 1043 | 5 | Kronecker 4 families | 1/0/2 | share `kron_vec` with t3 twin |
| t3weights_to_t3frameweights | 1055 | 6 | (tk, tt) → (down, up, left, right) | 2/0/4 | keep |
| fv_weighted_norm | 1078 | 1 | weighted coordinate norm | 5/3/5 | keep |
| fv_weighted_inner | 1090 | 2 | weighted coordinate inner | 3/2/4 | keep |

### tv_operations.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| tv_to_dense | 51 | 12 | Σ of 2d dense terms (+ base) | 4/31/71 | keep (independent oracle for `tv_to_t3`) |
| tv_orthogonal_gauge_projection | 89 | 17 | orthogonal projection onto gauge | 7/13/29 | keep |
| tv_oblique_gauge_projection | 146 | 24 | gauge fix preserving the tangent | 2/6/14 | keep |
| tv_to_t3 | 205 | 75 | doubled-rank block embedding | 5/16/40 | keep |
| tv_project_t3_onto_tangent_space | 339 | 3 | P_T(x) | 7/17/18 | keep (F1 changes its internals) |
| tv_project_dense_onto_tangent_space | 371 | 35 | P_T(Z), Z dense | 4/35/6 | keep |
| _check_lift_lengths | 452 | 8 | structural check | own 2 | keep |
| _tied_lift_groups | 469 | 7 | groups of a tied lift | own 2 + 1 | keep |
| tv_corewise_lift | 482 | 15 | frame coords → raw core variations | 9/28/7 | keep |
| tv_corewise_lift_transpose | 573 | 18 | its adjoint | 2/13/3 | keep |
| _tangent_stack_split | 649 | 3 | (|K|, |C|) | own 2 + 1 | keep |
| _pair_frame_leaves | 663 | 4 | pair two trees to depth n | own 1 + 1 | keep |
| _unpair_frame_leaves | 680 | 4 | inverse | own 1 | keep |
| tv_unstack_tangent_stack | 693 | 2 | split K | 1/1/5 | keep (or inline) |
| tv_stack_tangent_stack | 706 | 1 | stack K | 1/1/5 | inline (forwarder) |
| tv_unstack_frame_stack | 716 | 4 | split C | 1/2/5 | keep |
| tv_stack_frame_stack | 736 | 6 | stack C | 1/2/5 | keep |
| tv_gauge_residual | 756 | 19 | relative gauge violation | 5/24/32 | keep |
| _check_gauge_scale_shape | 838 | 8 | structural | own 1 + 1 | keep |
| tv_retract | 855 | 9 | t3svd(base + v) at base ranks | 6/7/12 | keep |

### ranks.py

| function | line | code | computes | callers | rec |
|---|---|---|---|---|---|
| normalize_max_ranks | 32 | 9 | cap spec → tuple | 9/4/0 | keep |
| compute_minimal_ranks | 53 | 63 | structurally minimal ranks (shared or not) | 8/29/21 | keep; one branch (F2), one form (F8) |
| oversampled_ranks | 178 | 34 | max(input, minimal(n+p, r+p)) | 11/31/18 | keep; ~8 lines (F8) |
| _edge_condition_number | 286 | 10 | σ₁/σ_k with conventions | own 2 | keep |
| edge_condition_numbers | 301 | 3 | map of the above | 2/3/9 | keep |
| _grow_capped_edges | 321 | 23 | greedy growth for `max_grow` | own 1 | F16 |
| compute_continuation_ranks | 366 | 51 | §5.4.1 rank continuation | 3/30/13 | keep; F16 |
| compute_raw_sweep_ranks | 525 | 49 | ranks `t3svd` outputs under caps | 4 (all ut3_svd)/0/3 | keep while F3 stands; drop `use_jax` |
| compute_orthogonal_representation_ranks | 611 | 25 | store ranks of Alg. 11 | 14/24/2 | keep; dedupe (F4) |
| compute_manifold_dim | 680 | 21 | dim of the fixed-rank manifold | 4/6/12 | keep |
| frame_has_minimal_ranks | 729 | 12 | frame ranks minimal? | 1/5/2 | keep |

### stacking.py

| function | line | code | computes | callers (lib = `stacking.<f>` calls) | rec |
|---|---|---|---|---|---|
| _is_branch | 39 | 1 | non-string sequence | own 5 | keep |
| tree_depth | 45 | 3 | nesting depth | 5/1/0 | keep |
| get_first_leaf | 52 | 3 | first leaf | 2/1/0 | keep |
| trees_have_same_structure | 59 | 8 | structural equality | 0 (only via apply_func) | fold into apply_func (F6) |
| apply_func_to_leaf_subtrees | 128 | 4 | map over leaf subtrees | 33/0/1 | keep (simplify) |
| stack | 155 | 26 | tree → stacked arrays | 9/2/– | keep, simplify (F7) |
| unstack | 286 | 23 | stacked arrays → tree | 8/0/– | keep |
| sum_leafs_along_axes | 417 | 3 | leafwise sum | 0 (commented caller) | remove (F6) |
| basic_ragged_unstack | 446 | 3 | forward with leading axes | 4/0/0 | inline (F7) |
| basic_ragged_stack | 460 | 5 | forward with leading axes | 6/0/0 | inline (F7) |
| basic_uniform_unstack | 476 | 3 | – | 0/0/0 | remove (F6) |
| basic_uniform_stack | 490 | 5 | – | 0/0/0 | remove (F6) |
| tree_zip | 507 | 8 | zip two trees | 0/1/1 | remove (F6) |

---

## 4. What is right and should stay

- **The zipper and its tangent** (`tt_zipper_left_to_right`, `tt_zipper_tangent_left_to_right`,
  tt_operations.py:161-279): a scan whose body is one line of mathematics (`Z ← Z A B`; the product rule
  with three `contract` terms); right-to-left by reversal. This is the model for the rest: it is why F1 and
  F15 are worth doing.
- **`linalg` SVD-pair primitives mirrored by transposition** (`right_svd = left_svd` on swapped axes, etc.):
  one implementation, three directions. The issue (F9) is only the extra tuple-bookkeeping layer above them.
- **`t3svd`'s unshared loop** (t3_svd.py:100-127): 15 lines, the paper's Algorithm 10 line for line.
- **`t3_orthogonal_representations` ragged path**: squash, down-orth, left sweep, right sweep with centers,
  up-orth — Algorithm 11 as four calls.
- **`t3_inner_product_corewise_hessian_from_sweep`**: the second derivative written as the product rule
  over named intermediates, in `contract` strings; the precompute split is used by Newton-CG to reuse the
  per-frame sweep across matvecs (geometry), so it is not indirection.
- **`fv_center_factors` / `fv_lift_factors` / `tv_corewise_lift`**: contraction-only, mathematics stated in
  the docstring matches the code (`S_iᵀ = ⟨U_i, H_i⟩`, `T_i` = zipper), damping through one primitive.
- **`tv_to_t3`**: the block-bidiagonal embedding written block by block; long but exactly the figure.
- **`tv_to_dense` via single-core terms**: an implementation independent of `tv_to_t3`, used as an oracle
  in 31 test refs.
- **The difference-norm algorithm inside the consistency residuals** (both terms left-orthogonal, block
  direct sum, one more sweep): accurate where `⟨x,x⟩−2⟨x,y⟩+⟨y,y⟩` is not. F5 is about the wrapping.
- **`compute_minimal_ranks`, `compute_orthogonal_representation_ranks`, `compute_manifold_dim`**: integer
  recurrences that mirror the sweeps; the uniform layer needs them to build masks without running SVDs.
  "Minimal ranks" and "orthogonal representation ranks" pull their weight. "Raw sweep ranks" pulls its
  weight only because `t3svd` under hard caps can leave non-minimal ranks and the uniform layer must know
  them statically; it stands or falls with F3.

---

## 5. Themes

1. **One mathematical object, one implementation.** The inner-product sweep (F1), the T3/frame
   constructors (F12), the Hadamard site merge (F10), orthogonality grams (F13), the TT difference norm
   (F5 twins) are each written two or three times, usually because a second caller arrived with a slightly
   different style (einsum vs `contract`, ragged vs polymorphic) or an import cycle.
2. **A generalization should contain its special case.** Where the grouped (shared) formula reduces to the
   unshared one on singleton groups, keep one code path (F2; `compute_manifold_dim` already does). Where it
   does not (T3-SVD, F3), say so and decide once.
3. **A flag that selects another layer's algorithm belongs in that layer.** `uniform_masks=` / `pad_masks=`
   put the uniform pad-safe sweep inside ragged functions with one caller (F4); the polymorphic functions
   that work for free on both layers (zippers, squash, absorb, dense chain) are fine.
4. **Robustness beyond the contract.** nan/inf guards, LinAlgError retries, overflow scaling (F5), defensive
   copies (F18), `use_jax` on host integer code (F8): each guards against an input the library does not
   promise to handle.
5. **Forwarders that compute an axis count.** `t3_stack/t3_unstack`, `basic_ragged_*`, `t3_squash_tails`,
   `tv_stack_tangent_stack`, `t3_left/right_orthogonalize`: one line of logic each (F7, F9, F13).
6. **A representation freedom that every consumer pays for.** Boundary bonds > 1 (F14) exist so `+` can
   concatenate cores without special-casing the ends; 29 consumers squash.

---

## 6. Not determined

- **F3 cost/quality**: how much the two-phase T3-SVD costs relative to the interlaced one, and whether its
  results under hard caps are worse; needs a benchmark and a look at `ut3_svd`.
- **F14 reach**: who outside this lane builds or relies on T3s with boundary bonds > 1 (frontend
  constructors, uniform layer, sampling, tests). Needs a frontend/uniform survey.
- **F4**: whether any uniform caller uses `t3_orthogonal_representations` on supercores *without*
  `uniform_masks` (I found none: `ut3_orthogonal_representations` always passes masks). If none, the
  function's polymorphism can go too.
- **F5**: which callers rely on a nan result rather than an exception (the optimizers' safe-mode checks
  threshold the residual; a nan fails the threshold the same way an exception would abort).
- **`fv_to_t3` uniform branch** (F13): no caller found by grep; not proven by running.
- I did not read `sharing.py`, the `ut3_*`/`utv_*`/`ufv_*` twins or the frontends beyond the call sites cited.
