# R6: does the ragged algebra read as the mathematics?

Files: `t3toolbox/backend/algebra/{t3_svd, t3_linalg, t3_orthogonalization, t3_operations, t3_conversions,
t3_constructors, tt_operations, tt_orthogonalization, tv_operations, fv_operations, fv_conversions}.py`
(all paths below are relative to `t3toolbox/backend/algebra/` unless they start with `t3toolbox/` or `docs/`).
`linalg` means `t3toolbox/backend/base/linalg.py`; `common` means `t3toolbox/backend/base/common.py`.

Three claims below were checked by running code (scripts in this folder, `r6_check*.py`, a few seconds each):
the `d == 1` branches of the inner-product sweep and of `tv_to_t3` disappear under the general formula (§3.2,
§3.3); the rewrite of `t3m_inplace_fused` with the library's SVD steps agrees with it to `1e-15` (§3.4); and the
uniform orthogonal representation with `squash_tails=False` on a T3 with boundary bonds above 1 returns a frame
whose base point is wrong (§6, D1).

A caveat on `entry_fragmentation.csv`: its call graph does not follow functions passed as values to
`xscan`/`xmap` (scan bodies) or as callables, so it reports `tt_left_orthogonalize` as reaching nothing. The
opening counts below are mine, from reading; they count every library function a reader must open, including
`linalg`'s SVD helpers, and leave out `contract`, `get_backend`, numpy.

---

## 1. Operations

| Operation | Mathematics | Entry | Openings / depth | Verdict |
|---|---|---|---|---|
| T3-SVD (unshared) | orthogonalize (D down, G right); for i: SVD the up-matricization of G_i (truncate n_i, push into B_i), SVD the left unfolding (truncate r_{i+1}, push into G_{i+1}) | `t3_svd.py:35` | 16 / 6 | **Reads as the mathematics** at the top (the 12-line loop, :112-125). Each step sits four levels deep, each level adding one small thing (tuple replace, push remainder, reshape, rank rule). |
| T3-SVD, grouped (shared factors) | TT-round; collect all centers H_i by one right sweep; per group one SVD of `[W2_{i1} \| … \| W2_{ik}]`; restore left orthogonality | `t3_svd.py:147` (`_t3svd_shared`) | 19 / 7 | **Followable with effort**: 139 lines with labelled phases; structural checks and an "insurance" re-tie precede the math; the singleton branch is the k=1 case of the group branch (§6). |
| Rank adjustment (lossless) | one uncapped sweep in a direction | `t3_svd.py:288` | 17 / 6 | **Followable with effort**: the shared path uses reversal, the unshared path writes both directions out (§6). |
| Left / right orthogonalization | D_i ← rows of SVD of B_i; (L_i, H_{i+1}) = left-SVD-pair(H_i, G_{i+1}); right = reverse ∘ left ∘ reverse | `t3_orthogonalization.py:76`, `:89`; `tt_orthogonalization.py:58`, `:115` | 7 / 5 | **Reads as the mathematics** at `t3_*` (3 lines each); `tt_left_orthogonalize`'s body is interleaved with the uniform pad-safe sweep and a `d == 1` branch (§3.1). |
| Up / down orthogonalization | per site, SVD of the up-matricization of G_i (resp. of B_i), push the remainder down (resp. up) | `t3_orthogonalization.py:128`, `:165` | 2 / 2 | **Reads as the mathematics**, but each map step is a hand copy of `linalg.up_svd_pair` / `linalg.down_svd_pair` (§6). |
| Orthogonal representations (frame + centers) | D, G' = down-orth(B, G); L = left-orth(G'); (R, H) = right-orth(L) with centers; (V, U) = up-orth(D, H) | `fv_conversions.py:123` | 12 / 5 (ragged path) | **Hard to follow**: the six lines of mathematics are spread through ~90 lines of a second (uniform, pad-safe, masked) computation selected by `uniform_masks=` (§3.1). |
| Inner product, norm | ⟨x,y⟩ = zipper of (G_x ×₂ B_x B_yᵀ, G_y) after left-orthogonalizing both; ‖x‖ = ‖last core‖ after left-orthogonalization | `t3_linalg.py:185`, `:230` | 9 / 5 | **Reads as the mathematics**, but the zipper is written out a second time inline (:215-221) instead of calling `tt_zipper_left_to_right` (§3.2). |
| Frame transpose of ⟨z,·⟩; corewise gradient | rebase z into the frame's Tucker basis, zip left against L and right against R, per core: one-hole environment env_i, then H_i = env_i ×₂ (B_z Dᵀ), V_i = ⟨env_i, U_i⟩ᵀ B_z | `t3_linalg.py:697`, `:754` | 10 / 4 | **Followable with effort**: three scan bodies, a `d == 1` branch, and the same sweep computed again by `t3_precompute_inner_product_sweep` (§3.2). |
| Corewise Hessian of ⟨z, Φ(θ)⟩ | product rule through the sweep: dotted zippers, dotted env, two output blocks | `t3_linalg.py:797`, `:857`, `:924` | 5 + 5 / 3 | **Followable with effort**: the docstring's formulas match the lines one to one; every contraction is written twice (uniform `'dC…'` and a ragged loop), and `d == 1` branches appear in both functions (§3.2). |
| Hadamard product, exact | Tucker: row-wise Khatri–Rao; TT: Kronecker of cores | `t3_linalg.py:251` | 0 / 0 | **Reads as the mathematics.** |
| t3m (a) form then round | t3svd(t3_mult(x, y)) | `t3_linalg.py:296` | 17 / 7 | **Reads as the mathematics** (two lines). |
| t3m (b) fused sweep | the T3-SVD sweep run on the product cores, formed one site at a time against right-orthogonal operands | `t3_linalg.py:325` | 10 / 6 | **Followable with effort**: 60 lines in one body that re-derive the T3-SVD site steps with `moveaxis`/`reshape` instead of calling them (§3.4). |
| t3m (c) swap | concatenate the two chains, bubble matching modes together by truncating swaps, merge pairs | `t3_linalg.py:514` | ~25 / 7 | **Hard to follow**: a mutable list of `[G, B, mode]` lists, a tracked center index, three private helpers, the merge step duplicating (b)'s site step (§3.4). |
| Addition | direct sum of every core on all three axes; Tucker cores stacked | `t3_linalg.py:52` | 0 / 0 | **Reads as the mathematics** (the eight-block `xnp.block`). |
| Scaling | scale one core | `t3_linalg.py:166` | 0 / 0 | Reads as the mathematics. |
| Resize | zero-pad or truncate each core | `tt_operations.py:126`, `t3_operations.py:179` | 1 / 1 | Reads as the mathematics. |
| Squash tails | contract the boundary bonds with ones | `tt_operations.py:47` | 1 / 1 | Reads as the mathematics (ragged); the uniform form needs a `d == 1` branch (§6). |
| Sum over a stack | fold the stack into the ranks block-diagonally, squash | `t3_linalg.py:92` | 1 / 1 | Followable; the axis normalization is a third of the body. |
| Tangent to dense | Σ of the 2d single-core-replacement terms | `tv_operations.py:51` | 5 / 3 | **Reads as the mathematics** (the definition, literally). |
| Tangent to T3 (doubled rank) | Tucker `[D_i; V_i]`; TT block core `[[R_i, 0],[H_i, L_i]]` over D and `[[0,0],[U_i,0]]` over V | `tv_operations.py:205` | 0 / 0 (+2 shared) | **Followable with effort**: first, middle, last and `d == 1` written as four formulas; the sharing pre/post-pass interleaved (§3.3). |
| Orthogonal gauge projection | V_i ← V_i − (V_i D_iᵀ) D_i; H_i ← H_i − L_i (L_iᵀ H_i), i < d−1 | `tv_operations.py:89` | 0 / 0 | **Reads as the mathematics** (§5). |
| Oblique gauge projection | the same, compensating through U_i and R_{i+1} | `tv_operations.py:146` | 0 / 0 | **Reads as the mathematics.** |
| Project T3 onto tangent space | gauge ∘ frame transpose | `tv_operations.py:339` | 10 / 4 | Reads at the top; inherits the frame transpose's issues. |
| Project dense onto tangent space | contract Z against the left and right interfaces around each mode, read off H_i, V_i, gauge | `tv_operations.py:371` | 1 / 1 | **Followable with effort**: the mathematics is under reshape bookkeeping (`cur`, `keep`, `lead`); the right reduction is redone per mode. |
| Retraction | t3svd(tv_to_t3(v, shift), ranks of the base point) | `tv_operations.py:855` | 18 / 7 | **Reads as the mathematics.** |
| Transport | project(new frame, tv_to_t3(v)) | frontend only, `t3toolbox/manifold.py:1367` | — | Reads as the mathematics. |
| Lift and its transpose | Ḃ_i = (S_iᵀ)^{+ε} V_i, Ġ_i = H_i ×₃ T_i^{+ε}, last slot undamped | `tv_operations.py:482`, `:573` | 2 / 1 | **Reads as the mathematics** unshared (two comprehensions); the tied groups add a fill-in loop with `None` placeholders. |
| Center and lift factors | T_i = right zipper of (L, R) at bond i+1; H_i = L_i T_i; S_iᵀ = ⟨U_i, H_i⟩; damped pseudo-inverses | `fv_operations.py:775`, `:884` | 3 / 2; 5 / 3 | **Reads as the mathematics** (§5). |
| Zero-point frame | Haar rows per group for D; identity prefixes for U, L, R; L_{d−1} = R_0 = 0 | `fv_operations.py:627` | 2 / 1 | Reads as the mathematics after 30 lines of structural checks. |
| Frame consistency residual | ‖T(D,L) − T(D,R)‖ / max(1, ‖T(D,R)‖) | `fv_operations.py:437` | 17 / 9 | **Followable with effort**: the formula is five lines at depth 2, behind two guard wrappers, using helpers that re-implement library functions (§3.5). |
| Centers consistency residual | max over i of ‖T_V[i] − T(D,L)‖, ‖T_H[i] − T(D,L)‖, relative | `fv_operations.py:509` | 17 / 9 | **Hard to follow**: as above plus a joint Tucker factoring with scale juggling inside the site loop. |
| Orthogonality residuals | max ‖gram − I‖ per family | `t3_orthogonalization.py:34`, `fv_operations.py:191` | 0–1 | Reads as the mathematics (written twice, §6). |
| Gauge residual | max ‖D_i V_iᵀ‖, ‖L_iᵀ H_i‖ over ‖v‖ | `tv_operations.py:756` | 1 / 1 | Reads as the mathematics (:828-835). |

---

## 2. Helpers

Every private and nested function, and lambdas with logic, in the eleven files. "Name" = does the name say what
it is to a mathematician (test 4).

| Helper | file:line | Lines | Callers | What it is | Class | Name |
|---|---|---|---|---|---|---|
| `_tt_squash_tails_ragged` | tt_operations:66 | 22 | 1 | squash, ragged form | P | role (`_ragged`) |
| `_tt_squash_tails_uniform` | tt_operations:90 | 34 | 1 | squash, supercore form | P | role (`_uniform`) |
| `squash_left` (nested) | tt_operations:103 | 5 | 1 | sum the left bond into slot 0 | F | yes |
| `squash_right` (nested) | tt_operations:109 | 5 | 1 | mirror | F | yes |
| `_tt_zipper_step` | tt_operations:161 | 10 | scan body | Z_{i+1} = Z_i A_i B_i | M | yes |
| `_tt_zipper_tangent_step` | tt_operations:205 | 13 | scan body | product rule of the zipper step | M | yes |
| `_tt_left_step` | tt_orthogonalization:25 | 9 | scan body | (L_i, H_{i+1}) = left-SVD-pair(H_i, G_{i+1}) | M | yes |
| `_tt_left_step_pad_safe` | tt_orthogonalization:36 | 20 | scan body | the same step through `pad_safe_svd`, uniform masks | M+P | yes |
| `_up_orthogonalize_tt_cores_step` | t3_orthogonalization:102 | 24 | map body | up-SVD of G_i, remainder into B_i | M, **D** of `linalg.up_svd_pair` | yes |
| `_down_orthogonalize_tucker_cores_step` | t3_orthogonalization:144 | 19 | map body | SVD of B_i, remainder into G_i | M, **D** of `linalg.down_svd_pair` | yes |
| `_up_matricization` | t3_svd:130 | 6 | 1 | W2 of a core | M | yes |
| `_reversed_groups` | t3_svd:138 | 7 | 1 | partition under i → d−1−i | P | yes |
| `_t3svd_shared` | t3_svd:147 | 139 | 2 | the grouped T3-SVD | M | yes |
| `kron_vec` (nested) | t3_operations:417 | 3 | 1 | Kronecker of weight vectors | M, **D** of `kv` | yes |
| `_gather_summed_axes` (nested) | t3_linalg:141 | 5 | 1 | move summed stack axes together | P | yes |
| `_t3m_swap_pair` | t3_linalg:417 | 34 | 1 | swap two adjacent chain cores by a truncated SVD | M | yes |
| `_t3m_contract_pair` | t3_linalg:453 | 37 | 1 | merge a same-mode pair into a product site | M, **D** of t3m_inplace_fused:385-401 | partly |
| `_t3m_move_center` | t3_linalg:492 | 20 | 1 | move the orthogonality center (mutates the list) | M | yes |
| `_inner_product_rebasis_step` | t3_linalg:665 | 11 | map body | G_z ×₂ (B_z Dᵀ) | M, **D** (precompute's zB, G2) | yes |
| `_inner_product_variations_step` | t3_linalg:678 | 17 | map body | env_i, then H_i and V_i; recomputes B_z Dᵀ | F | role (`_variations_step`) |
| `_inner_product_frame_transpose` | t3_linalg:697 | 55 | 2 (one cross-module) | Eᵀ z | M, **D** of `t3_precompute_inner_product_sweep` | yes |
| `_check_lift_lengths` | tv_operations:452 | 15 | 2 | mode counts agree | V | yes |
| `_tied_lift_groups` | tv_operations:469 | 11 | 3 | the groups, checked against the filters | V+P | yes |
| `_tangent_stack_split` | tv_operations:649 | 12 | 2 | (\|K\|, \|C\|) | P | yes |
| `_pair_frame_leaves` | tv_operations:663 | 15 | 1 | zip two trees to depth \|C\| | P | yes |
| `_unpair_frame_leaves` | tv_operations:680 | 11 | 1 | inverse | P | yes |
| `_check_gauge_scale_shape` | tv_operations:838 | 15 | 2 | `scale` broadcasts to K+C | V | yes |
| `_dev` (nested) | fv_operations:214 | 2 | 1 | max \|gram − I\| | F | role |
| `_tucker_down_factors` | fv_operations:237 | 15 | 2 | R_i with B_i = R_iᵀ Q_i | M, **D** of `_down_orthogonalize_tucker_cores_step` | yes |
| `_tt_absorb_down_factors` | fv_operations:254 | 7 | 2 | G_i ×₂ R_i | F | yes |
| `_tt_left_orthogonal_form` | fv_operations:263 | 10 | 3 | squash, left-orthogonalize | M (squash re-implemented: **D** of `tt_squash_tails`) | yes |
| `_largest_magnitude` | fv_operations:275 | 9 | 2 | scale for an overflow-safe norm | P (numerical) | yes |
| `_tt_left_orthogonal_norm` | fv_operations:286 | 14 | 3 | ‖last core‖, overflow-safe | M | yes |
| `_tt_core_direct_sum` | fv_operations:302 | 14 | 1 | TT core of a sum of TTs (shared mode index) | M | yes |
| `_tt_difference_norm` | fv_operations:318 | 16 | 2 | ‖TT(x) − TT(y)‖ | M | yes |
| `_zero_stack_elements_that_are_not_finite` | fv_operations:336 | 19 | 2 | zero out stack elements with nan/inf | V | yes |
| `clean` (nested) | fv_operations:350 | 3 | 1 | one `where` | P | role |
| `_relative_residual` | fv_operations:357 | 9 | 2 | num / max(1, den), nan if not finite | M+V | yes |
| `_per_stack_element_if_the_svd_fails` | fv_operations:368 | 22 | 2 | retry per element on `LinAlgError` | V | control flow, not mathematics |
| `_frame_residual_of` | fv_operations:392 | 11 | callable | the frame residual on finite cores | M | yes |
| `_centers_residual_of` | fv_operations:405 | 30 | callable | the centers residual on finite cores | M | yes |
| `_identity_prefix` | fv_operations:601 | 10 | 1 | ones on the leading diagonal | M | yes |
| `_haar_rows` | fv_operations:613 | 12 | 1 | seeded Haar orthonormal rows | M | yes |
| `kv` (nested) | fv_operations:1048 | 3 | 1 | Kronecker of weight vectors | M, **D** of `kron_vec` | no (`kv`) |
| two lambdas | fv_conversions:181-182 | 1+1 | 1 | rebind the uniform down/up steps | P | — |
| `osc` lambda | t3_linalg:562 | 1 | 1 | oversampled cap | P | role |
| `bcast2`, `bcast3` lambdas | tv_operations:263-264 | 1+1 | 1 | broadcast frame cores to K+C | P | role |

Counts (49 entries, counting each lambda): **M 23** (of which **D 8**: the two map steps that copy `linalg`'s
pair functions, `_tucker_down_factors`, the frame transpose and its rebasis step, `_t3m_contract_pair`, and the
two identical Kronecker helpers), **M+P 1**, **F 5**, **P 14**, **V 4**, **M+V / V+P 2**. No dead private
helpers. Names: about ten fail test 4: form or role suffixes (`_ragged`, `_uniform`, `_variations_step`),
`kv`, `clean`, `_dev`, `osc`, `bcast2/3`, and `_per_stack_element_if_the_svd_fails` (it names control flow).

By the brief's standard this folder is in good shape: most helpers are M, named mathematically, with one
caller or as scan bodies. The trouble is not fragments; it is (i) the same mathematics written more than once,
and (ii) a few bodies where a second computation is interleaved with the first.

---

## 3. The hardest cases

### 3.1 The orthogonal representation, with the uniform pad-safe sweep inside it

**Mathematics** (Algorithm 11 of the t4s paper, left-then-right):

    (D, G') = down-orthogonalize(B, G)            # D_i row-orthonormal
    L       = left-orthogonalize(G')
    (R, H)  = right-orthogonalize(L), keeping the centers H_i
    (V, U)  = up-orthogonalize(D, H)              # U_i up-orthonormal, V_i the Tucker centers
    frame = (D, U, L, R), centers = (V, H)

**Current code**, `fv_conversions.py:174-267` (trimmed; the ragged path is the lines without `uniform_masks`):

```python
    is_uniform = is_ndarray(x[0])
    if uniform_masks is not None and not is_uniform:
        raise ValueError('uniform_masks is only meaningful for uniform (supercore) input')
    if is_uniform:
        down_orthogonalize_tucker_cores = lambda x: uniform_orth.down_orthogonalize_tucker_supercores(*x)
        up_orthogonalize_tt_cores = lambda x: uniform_orth.up_orthogonalize_tt_supercores(*x)
    else:
        down_orthogonalize_tucker_cores = ragged_orth.t3_down_orthogonalize_tucker_cores
        up_orthogonalize_tt_cores = ragged_orth.t3_up_orthogonalize_tt_cores
    if squash_tails:
        x = (x[0], tt_operations.tt_squash_tails(x[1]))
    if uniform_masks is not None:
        shape_u, tkm_u, ttm_u = uniform_masks
        ...                                                         # 10 lines of shapes and squashed masks
        down_r = np.minimum(tkm_u.sum(axis=-1), shape_col)          # 1. Tucker down-orth
        bond_r = ttm_sq.sum(axis=-1)
        left_r = np.array(np.broadcast_to(bond_r, bond_r.shape), dtype=int)
        for i in range(d_u - 1):                                    # 2. left sweep, original bonds
            left_r[i + 1] = np.minimum(left_r[i] * down_r[i], bond_r[i + 1])
        right_r = np.array(left_r, copy=True)
        for i in range(d_u - 1, 0, -1):                             # 3. right sweep, left chain
            right_r[i] = np.minimum(left_r[i], down_r[i] * right_r[i + 1])
        up_r = np.minimum(down_r, left_r[:-1] * right_r[1:])        # 4. the up step
    if not already_left_orthogonal:
        if uniform_masks is None:
            down_tucker_cores, tt_cores = down_orthogonalize_tucker_cores(x)
            left_tt_cores = orth.tt_left_orthogonalize(tt_cores)
        else:
            down_tucker_cores, tt_cores = uniform_orth.down_orthogonalize_tucker_supercores(
                x[0], x[1], row_mask=prefix_mask(shape_col, N_u), col_mask=tkm_u,
                out_mask=prefix_mask(down_r, min(tkm_u.shape[-1], N_u)))
            down_masks = prefix_mask(down_r, down_tucker_cores.shape[-2])
            left_tt_cores = orth.tt_left_orthogonalize(
                tt_cores, pad_masks=uniform_orth._tt_left_sweep_pad_masks(ttm_sq, down_masks, left_r))
    else:
        down_tucker_cores, left_tt_cores = x
    if uniform_masks is not None:
        down_masks = prefix_mask(down_r, down_tucker_cores.shape[-2])
    if uniform_masks is None:
        right_tt_cores, tt_variations = orth.tt_right_orthogonalize(left_tt_cores, return_variation_cores=True)
    else:
        left_masks = prefix_mask(left_r, left_tt_cores.shape[-1])
        right_tt_cores, tt_variations = orth.tt_right_orthogonalize(
            left_tt_cores, return_variation_cores=True,
            pad_masks=uniform_orth._tt_left_sweep_pad_masks(left_masks[::-1], down_masks[::-1], right_r[::-1]))
    if uniform_masks is None:
        tucker_variations, up_tt_cores = up_orthogonalize_tt_cores((down_tucker_cores, tt_variations))
    else:
        ...                                                         # 7 lines: kron mask, pad-safe up step
    frame = (down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores)
    variation = (tucker_variations, tt_variations)
    return frame, variation
```

and inside, `tt_orthogonalization.py:78-112`:

```python
    is_uniform = is_ndarray(tt_cores)
    ...
    if pad_masks is not None and not is_uniform:
        raise ValueError('pad_masks is only meaningful for the uniform (supercore) representation')
    init = tt_cores[0]
    if pad_masks is None:
        step, xs = _tt_left_step, (tt_cores[1:],)
    else:
        step, xs = _tt_left_step_pad_safe, (tt_cores[1:],) + tuple(pad_masks)
    if len(xs[0]) > 0:  # >1 core to sweep
        Hf, (LL0, HH0) = xscan(step, init, xs)
    else:
        Hf = init; LL0 = (); HH0 = ()
    if is_uniform:
        Hf1 = Hf.reshape((1,) + Hf.shape)
        if len(xs[0]) > 0:
            left_tt_cores = xnp.concatenate([LL0, Hf1]); var_tt_cores = xnp.concatenate([HH0, Hf1])
        else:
            left_tt_cores = Hf1; var_tt_cores = Hf1
    else:
        left_tt_cores = tuple(LL0) + (Hf,); var_tt_cores = tuple(HH0) + (Hf,)
```

**What makes it hard.**
- *Two functions interleaved by a flag* (test 6): of ~90 body lines, about 15 are the ragged algorithm and about
  50 are the uniform pad-safe algorithm; every one of the four steps has an `if uniform_masks is None … else`.
  The reader has to hold two algorithms and read each line twice.
- *The kernel is not mask-free.* `docs/contributor/uniform_polymorphism.md` describes the shared kernel as "the
  mathematics, mask-free" and puts the masks in the twin; this function builds rank recurrences and masks itself
  (:191-215) and imports the uniform module (`fv_conversions.py:19`). The same page also records the
  optional-argument choice as deliberate ("rather than splitting into two copies"), so this is a recorded design,
  and whether to change it is the maintainer's call.
- *One object computed twice in one call.* Lines 206-215 recompute the rank recurrence that
  `ranks.compute_orthogonal_representation_ranks` (`ranks.py:663-674`) holds, and the uniform twin calls that
  function right afterwards (`ufv_conversions.py:111-112`). The two copies differ on unsquashed tails, which is a
  live bug (§6, D1).
- *A `d == 1` special case forced from below* (`tt_orthogonalization.py:90-104`): `ragged_scan` returns no
  output tuples on an empty sequence (`common.py:172-186`, the `ys_list` is only sized when `ii == 0`), so the
  caller must avoid an empty scan; then the uniform `concatenate` needs the same guard.
- Openings for the ragged path: 12, depth 5. With masks: 6 more (`down_orthogonalize_tucker_supercores`,
  `_tt_left_sweep_pad_masks`, `_tt_left_step_pad_safe`, `pad_safe_svd`, `up_orthogonalize_tt_supercores`,
  `prefix_mask`).

**Rewrite sketch.** The ragged function as the algorithm, and the pad-safe sweep as its own function in the
uniform layer, which already owns `_tt_left_sweep_pad_masks` and the supercore steps.

```python
# fv_conversions.py -- the mathematics, mask-free, ragged or (unmasked) supercores
def t3_orthogonal_representations(x, already_left_orthogonal=False, squash_tails=True):
    B, G = x
    if squash_tails:
        G = tt_operations.tt_squash_tails(G)
    if already_left_orthogonal:
        D, L = B, G
    else:
        D, G = _down_orthogonalize(B, G)                 # ragged: t3_down_orthogonalize_tucker_cores
        L = orth.tt_left_orthogonalize(G)
    R, H = orth.tt_right_orthogonalize(L, return_variation_cores=True)
    V, U = _up_orthogonalize(D, H)                       # ragged: t3_up_orthogonalize_tt_cores
    return (D, U, L, R), (V, H)

# ufv_conversions.py -- the uniform twin: masks in, the same four steps pad-safe, masks out
def ut3_orthogonal_representations(data, already_left_orthogonal=False, squash_tails=True):
    D, G, shape, (tkm, ttm) = ...masked input...
    down_r, up_r, left_r, right_r = ranks.compute_orthogonal_representation_ranks(...)   # ONE recurrence
    D, G = ut3_orth.down_orthogonalize_tucker_supercores(D, G, row_mask=..., col_mask=tkm, out_mask=...)
    L    = ut3_orth.left_orthogonalize_tt_supercore_pad_safe(G, bond_masks=ttm, mid_masks=..., new_ranks=left_r)
    R, H = ut3_orth.right_orthogonalize_tt_supercore_pad_safe(L, ...)      # reversal inside
    V, U = ut3_orth.up_orthogonalize_tt_supercores(D, H, row_mask=..., col_mask=..., out_mask=...)
    ...build the frame and variation masks from the same four rank arrays...

# tt_orthogonalization.py -- one sweep, no pad_masks argument
def tt_left_orthogonalize(G, return_variation_cores=False):
    _, _, xscan = get_backend(is_ndarray(G), tree_contains_jax(G))
    if len(G) == 1:                                       # see the cost note
        return (G, G) if return_variation_cores else G
    H_last, (L_first, H_first) = xscan(_tt_left_step, G[0], (G[1:],))
    L = xcat(L_first, xprepend(H_last, G[:0]))            # L_0..L_{d-2}, then the remainder
    ...
```

(The names `left_orthogonalize_tt_supercore_pad_safe` are placeholders to show where the code goes, not proposals.)

**Honest cost.** The four-step skeleton then exists twice, once per layer (about 8 lines each), which is exactly
what the current design avoids; a change to the algorithm's order (as happened on 2026-08-22, `ranks.py:649-651`)
must then be made in both, and in the rank recurrence. The pad-safe left sweep's scan and concatenation (~15
lines) move to the uniform module rather than disappear. The compiled program is unchanged (the same steps run).
The `d == 1` guard stays unless `ragged_scan` learns to return the right number of empty outputs, which it
cannot without calling the step; the alternative that avoids an empty scan (start from an identity carry and
push the final remainder back into the last core) costs one extra SVD per sweep. Unsure: whether the
mask-free uniform path (`is_uniform` with no masks, the two lambdas) has users outside the library; no library
caller passes supercores without masks.

### 3.2 The inner-product sweep, written three times, with `d == 1` branches

**Mathematics.** For z = (B_z, G_z) and a frame (D, U, L, R):
zB_i = B_z,i D_iᵀ; G2_i = G_z,i ×₂ zB_i; ZL = left zipper of (G2, L); ZR = right zipper of (G2, R);
env_i = ZL_i G_z,i ZR_{i+1} (the one-hole environment). Then
- ⟨x, y⟩ is the last left zipper at the frame (B_y, ·, G_y, ·) (one sweep, no env);
- the frame transpose is H_i = env_i ×₂ zB_i, V_i = ⟨env_i, U_i⟩ᵀ B_z,i;
- the corewise gradient is the frame transpose at (B, G, G, G);
- the corewise Hessian differentiates each of zB, G2, ZL, ZR, env along a direction.

**Current code.** The sweep appears in three forms.

`t3_linalg.py:215-221` (inner product, zipper inline):
```python
    M_sp = xnp.ones(stack_shape + (r0_x, r0_y))
    for Bx_ai, Gx_sat, By_bi, Gy_pbq in zip(tucker_cores_x, tt_cores_x, tucker_cores_y, tt_cores_y):
        tmp_ab = xnp.einsum('...ai,...bi->...ab', Bx_ai, By_bi)
        tmp_sbt = xnp.einsum('...sat,...ab->...sbt', Gx_sat, tmp_ab)
        tmp_pbt = xnp.einsum('...sp,...sbt->...pbt', M_sp, tmp_sbt)
        tmp_tq = xnp.einsum('...pbt,...pbq->...tq', tmp_pbt, Gy_pbq)
        M_sp = tmp_tq
```

`t3_linalg.py:733-751` (frame transpose; its two map bodies at :665 and :678 each compute B_z Dᵀ):
```python
    (other_tt_cores2,) = xmap(_inner_product_rebasis_step, (other_tt_cores, other_tucker_cores, down_tucker_cores))
    if len(other_tt_cores2) == 1:
        ss = other_tt_cores2[0].shape[:-3]
        zipper_left2right = (xnp.ones(ss + (other_tt_cores2[0].shape[-3], left_tt_cores[0].shape[-3])),)
        zipper_right2left = (xnp.ones(ss + (other_tt_cores2[0].shape[-1], right_tt_cores[0].shape[-1])),)
    else:
        zipper_left2right = tt_operations.tt_zipper_left_to_right(other_tt_cores2[:-1], left_tt_cores[:-1])
        zipper_right2left = tt_operations.tt_zipper_right_to_left(other_tt_cores2[1:], right_tt_cores[1:])
    ungauged_tt_variations, ungauged_tucker_variations = xmap(
        _inner_product_variations_step,
        (zipper_left2right, zipper_right2left, other_tt_cores, other_tucker_cores, outer_tt_cores, down_tucker_cores))
```

`t3_linalg.py:836-854` (the precomputed sweep for the Hessian: the same zB, G2, zippers, env, with θ's cores in
the frame's place), and the same `d == 1` branch again at :842-845 and :971-974.

**What makes it hard.**
- *Same mathematics three times* (test 7): one sweep, three codings (an inline 4-einsum loop with letters
  `s a t p b q`; two scan bodies with `x i y`; `contract` strings with `C a z b`). The docstring of the
  precomputed sweep (`:819-820`) says its intermediates "are exactly the intermediates of the gradient", which is
  true, and the gradient does not use them.
- *Special cases* (test 6): the three `d == 1` branches exist only because `tt_zipper_left_to_right` reads its
  start shape off `coresA[0]` (`tt_operations.py:189-190`) and so cannot zip an empty chain. Zipping the **full**
  chain and dropping the last (resp. first) matrix gives the same d matrices and has no empty case (checked,
  `r6_check.py`, d = 1..4).
- *Two contractions of B_z Dᵀ in one operation* (`:673` and `:690`).
- *Naming*: `other_tucker_cores`, `outer_tt_cores = up_tt_cores` (:724, a second name for U), `BD`, `env`.

**Rewrite sketch** (checked against the current functions for d = 1, 2, 3, with tails above 1 on θ and a K stack
on z, `r6_check3.py`):

```python
def t3_precompute_inner_product_sweep(z, D, L, R):     # the one sweep; the gradient passes (B, G, G)
    B_z, G_z = z
    G_z = tt_operations.tt_squash_tails(G_z)
    d = len(D)
    zB  = tuple(contract('KCzn,Cun->KCzu', B_z[i], D[i]) for i in range(d))        # z's Tucker in D's basis
    G2  = tuple(contract('KCazb,KCzu->KCaub', G_z[i], zB[i]) for i in range(d))
    ZL  = tt_operations.tt_zipper_left_to_right(G2, L)        # d+1: ZL[i] = everything left of core i
    ZR  = tt_operations.tt_zipper_right_to_left(G2, R)        # d+1: ZR[i+1] = everything right of core i
    env = tuple(contract('KCxa,KCxzc,KCcb->KCazb', ZL[i], G_z[i], ZR[i + 1]) for i in range(d))
    return zB, G2, ZL, ZR, env

def _inner_product_frame_transpose(frame, z):           # E^T z
    D, U, L, R = frame
    zB, _, _, _, env = t3_precompute_inner_product_sweep(z, D, L, R)
    H = tuple(contract('KCazb,KCzu->KCaub', env[i], zB[i]) for i in range(len(D)))
    V = tuple(contract('KCazb,Caub,KCzn->KCun', env[i], U[i], z[0][i]) for i in range(len(D)))
    return V, H

def t3_inner_product(x, y, use_orthogonalization=True):
    ...squash, optionally left-orthogonalize, stack check (unchanged)...
    (B_x, G_x), (B_y, G_y) = x, y
    G_xy = tuple(contract('Caib,Cio,Cjo->Cajb', G, bx, by) for G, bx, by in zip(G_x, B_x, B_y))
    return xnp.sum(tt_operations.tt_zipper_left_to_right(G_xy, G_y)[-1], axis=(-2, -1))
```

In the Hessian, `tt_zipper_tangent_left_to_right(G2, G, G2d, Gd, zippers=ZL)[:-1]` and the right-hand
counterpart with `zippers=ZR` then also need no `d == 1` branch, since the sweep now holds the full zippers that
the tangent zippers already accept (`tt_operations.py:226`, `:273`).

**Honest cost.** One extra zipper step per side (the contraction of the whole chain, d+1 matrices instead of d),
a few percent of the sweep. The precomputed sweep's output tuple changes length (ZL, ZR become d+1), and its
uniform twin and its callers must follow; the uniform branch of the precomputed sweep (`'dC…'` strings) would
need the same `K` group. It changes a public function's signature (θ's cores → the frame's D, L, R), which the
maintainer may prefer to avoid by keeping a θ-taking wrapper. The `contract` group solver must place an empty `K`
when z is unstacked: it did in the check. Unsure: whether the uniform side's vectorized `'dC…'` form and this
per-core form should be one function; that is the open "two layouts in one body" question (§4, H3).

### 3.3 The tangent as a doubled-rank T3: four formulas for one block core

**Mathematics.** With Tucker cores [D_i; V_i], the tangent is the T3 whose TT core at every mode is the block
core, over the D slot and the V slot of the Tucker index,

    [[R_i, 0], [H_i, L_i]]   and   [[0, 0], [U_i, 0]]

with the left boundary entering on the second block row and the right boundary leaving on the first block
column. The shifted tangent (base point + v) replaces H_{d−1} by H_{d−1} + L_{d−1}.

**Current code**, `tv_operations.py:281-334`: a `d == 1` branch, then a first core, a middle loop, a last core,
each with its own `concatenate` pattern and zero blocks named `Z`, `Z001`, `Z100`, `Z101`, `Z111`:

```python
    if num_cores == 1:
        H = tt_variations[0]; U = up_tt_cores[0]
        if include_shift:
            H = left_tt_cores[0] + H
        G = xnp.concatenate([H, U], axis=-2)
        return (x_tucker_cores[0],), (G,)
    # First TT core.
    ...
    Z = xnp.zeros(ss + (U.shape[-3], U.shape[-2], L.shape[-1]))
    G_top = xnp.concatenate([H, L], axis=-1); G_bot = xnp.concatenate([U, Z], axis=-1)
    G = xnp.concatenate([G_top, G_bot], axis=-2)
    # Middle TT cores.
    for ii in range(1, num_cores - 1):
        ...four zero blocks...
        G_top = xnp.concatenate([xnp.concatenate([R, Z001], axis=-1), xnp.concatenate([H, L], axis=-1)], axis=-3)
        G_bot = xnp.concatenate([xnp.concatenate([Z100, Z101], axis=-1), xnp.concatenate([U, Z111], axis=-1)], axis=-3)
        G = xnp.concatenate([G_top, G_bot], axis=-2)
    # Last TT core.
    ...
    if include_shift:
        G_top = xnp.concatenate([R, Lf + H], axis=-3)
    else:
        G_top = xnp.concatenate([R, H], axis=-3)
```

Before this, :244-253 substitutes the shared-group directions and centers, and :274-279 re-ties the Tucker cores.

**What makes it hard.** One block formula written four times (test 7), the shift handled in two places (test 6),
the sharing pre- and post-pass interleaved with the embedding (test 5). The boundary cores are not special
mathematically: they are slices of the general block core.

**Rewrite sketch** (checked against `tv_to_t3` for d = 1, 2, 4, with and without the shift, `r6_check.py`):

```python
    H = list(tt_variations)
    if include_shift:
        H[-1] = H[-1] + left_tt_cores[-1]                    # base point + v: the last centre gains L
    B_out = tuple(xnp.concatenate([D[i], V[i]], axis=-2) for i in range(d))
    G_out = []
    for i in range(d):
        Z = lambda a, n, b: xnp.zeros(ss + (a, n, b))
        rR0, rR1 = R[i].shape[-3], R[i].shape[-1]
        rL0, rL1 = L[i].shape[-3], L[i].shape[-1]
        over_D = xnp.block([[[R[i]], [Z(rR0, nD_i, rL1)]],        # [[R, 0],
                            [[H[i]], [L[i]]]])                    #  [H, L]]
        over_V = xnp.block([[[Z(rR0, nU_i, rR1)], [Z(rR0, nU_i, rL1)]],
                            [[U[i]],              [Z(rL0, nU_i, rL1)]]])
        G = xnp.concatenate([over_D, over_V], axis=-2)
        if i == 0:     G = G[..., rR0:, :, :]                     # the left boundary enters on the L row
        if i == d - 1: G = G[..., :, :, :rR1]                     # the right boundary leaves on the R column
        G_out.append(G)
```

(`xnp.block` nesting as in `t3_add`; the check used plain slice assignment.) The sharing substitution stays a
preamble, as now.

**Honest cost.** The boundary cores are built at full block size and then sliced: two extra zero blocks per
boundary core, negligible. Slicing keeps the boundary bonds at the frame's own sizes, so tails above 1 on the
frame behave as now. Unsure: whether jax traces the slice as cheaply as the current direct construction (it
should; static slices).

### 3.4 The Hadamard product with truncation: the T3-SVD site step written out again

**Mathematics.** Method (b) is the T3-SVD sweep run on the product T3, whose core at site i (with the carry Z on
its left) is P_i = Z ×₁ (G_x,i ⊗ G_y,i) with Tucker factor W_i = B_x,i ⊙ B_y,i. Since both operands are
right-orthogonal, so is the product, and the T3-SVD per-site steps apply as they are: orthonormalize W (lossless),
truncate the Tucker edge by the up-SVD of P_i, truncate the bond by the left SVD and carry the remainder.

**Current code**, `t3_linalg.py:373-412`:

```python
    for ii in range(d):
        Gxi, Gyi, Bxi, Byi = Gx[ii], Gy[ii], Bx[ii], By[ii]
        t = carry.shape[-3]
        nA, cA = Gxi.shape[-2], Gxi.shape[-1]
        nB, cB = Gyi.shape[-2], Gyi.shape[-1]
        N = Bxi.shape[-1]
        P, C2 = nA * nB, cA * cB
        site = xnp.einsum('...tab,...anc,...bme->...tnmce', carry, Gxi, Gyi)  # [t, nA, nB, cA, cB]
        site = site.reshape(stack + (t, P, C2))
        W = xnp.einsum('...nx,...mx->...nmx', Bxi, Byi).reshape(stack + (P, N))
        Uw, sw, Vt = linalg.truncated_svd(W)
        Btilde_full = Vt
        Mw = xnp.einsum('...pk,...k->...pk', Uw, sw)
        site = xnp.einsum('...tpc,...pk->...tkc', site, Mw)
        k = site.shape[-2]
        env = xnp.moveaxis(site, -2, -3).reshape(stack + (k, t * C2))
        Qt, st, Vt2 = linalg.truncated_svd(env, max_rank=mtr[ii], rtol=rtol, atol=atol)
        ntil = Qt.shape[-1]
        out_tucker.append(xnp.einsum('...kr,...kN->...rN', Qt, Btilde_full))
        site = (xnp.einsum('...r,...rc->...rc', st, Vt2).reshape(stack + (ntil, t, C2)))
        site = xnp.moveaxis(site, -3, -2)
        if ii < d - 1:
            A = site.reshape(stack + (t * ntil, C2))
            Ac, sc, Vc = linalg.truncated_svd(A, max_rank=mrr[ii + 1], rtol=rtol, atol=atol)
            rnew = Ac.shape[-1]
            out_tt.append(Ac.reshape(stack + (t, ntil, rnew)))
            carry = (xnp.einsum('...r,...rc->...rc', sc, Vc).reshape(stack + (rnew, cA, cB)))
        else:
            out_tt.append(site.reshape(stack + (t, ntil, C2)))
```

The middle block (W, its SVD, the Tucker truncation) is written a second time in `_t3m_contract_pair`
(`t3_linalg.py:476-488`). Method (c) keeps its chain as a list of mutable `[G, B, mode]` lists that
`_t3m_move_center` edits in place (`:504-510`).

**What makes it hard.** The reader must recognise "up-SVD with remainder kept in the core" in a
`moveaxis`/`reshape`/`truncated_svd`/`moveaxis` sequence, and "left SVD with remainder carried" in another; the
library has named functions for both (`linalg.up_svd`, `linalg.left_svd`, `linalg.down_svd_pair`), which
`t3_down_svd_tt_core` uses. Locals carry no axis suffixes (`site`, `env`, `t`, `P`, `C2`, `Mw`, `Ac`, `sc`); `C2` and
`T` reuse letters that mean other things in the library (`C` the base-point stack, `T_i` the bond factors).

**Rewrite sketch** (agrees with `t3m_inplace_fused` to 3e-15 on fixed caps, `rtol`, per-position caps and a
stacked input, `r6_check2.py`):

```python
    Gx = orth.tt_right_orthogonalize(tt_operations.tt_squash_tails(Gx))
    Gy = orth.tt_right_orthogonalize(tt_operations.tt_squash_tails(Gy))
    Z_Cxab = xnp.ones(C + (1, 1, 1))                         # carry: new bond x, then the bonds of x and y
    for ii in range(d):
        P_Cxijcd = contract('Cxab,Caic,Cbjd->Cxijcd', Z_Cxab, Gx[ii], Gy[ii])    # the product core at site i
        P_Cxkc = P_Cxijcd.reshape(C + (x, ni * nj, cx * cy))
        W_Cko = contract('Cio,Cjo->Cijo', Bx[ii], By[ii]).reshape(C + (ni * nj, N))   # Khatri-Rao factor
        P_Cxkc, W_Cko, _ = linalg.down_svd_pair(P_Cxkc, W_Cko)                        # W row-orthonormal
        U_Cxkc, s_Ck, Vt_Ckl = linalg.up_svd(P_Cxkc, max_rank=max_n[ii], rtol=rtol, atol=atol)  # Tucker edge
        B_out.append(contract('Ckl,Clo->Cko', Vt_Ckl, W_Cko))
        P_Cxkc = U_Cxkc * s_Ck[..., None, :, None]
        if ii < d - 1:                                                               # TT bond i+1
            A_Cxky, s_Cy, Vt_Cyc = linalg.left_svd(P_Cxkc, max_rank=max_r[ii + 1], rtol=rtol, atol=atol)
            G_out.append(A_Cxky)
            Z_Cxab = (s_Cy[..., :, None] * Vt_Cyc).reshape(C + (s_Cy.shape[-1], cx, cy))
        else:
            G_out.append(P_Cxkc)
```

`_t3m_contract_pair` then becomes the same three lines (`down_svd_pair`, `up_svd`, absorb) on its own site.

**Honest cost.** Uses the existing named steps; no new code. Numerically the same SVDs (bitwise may differ, which
is don't-care). Repetition: the "product site" three lines appear in (b) and (c); a shared helper for them is an
option. Method (c)'s mutable chain is a separate matter; a rewrite as a tuple rebuilt per swap is possible but I
did not check it.

### 3.5 The consistency residuals: five lines of mathematics behind guards and copies

**Mathematics.** ‖T(D, L) − T(D, R)‖ / max(1, ‖T(D, R)‖), computed through the cores: factor each Tucker core once,
absorb the factor into both TT chains, bring both to left-orthogonal form, take the norm of the difference TT.
The centers residual is the same with one core replaced at a time.

**Current code.** The formula, `fv_operations.py:396-402`:

```python
    DD, LL, RR = families
    factors = _tucker_down_factors(DD)                                    # D is shared: once for both terms
    through_left = _tt_left_orthogonal_form(_tt_absorb_down_factors(LL, factors))
    through_right = _tt_left_orthogonal_form(_tt_absorb_down_factors(RR, factors))
    num = _tt_difference_norm(through_left, through_right)
    den = _tt_left_orthogonal_norm(through_right)
    return _relative_residual(num, den)
```

reached from the public function by passing it as a callable into a guard, `:503-506`:

```python
    finite_C, families = _zero_stack_elements_that_are_not_finite(
        (down_tucker_cores, left_tt_cores, right_tt_cores), n_stack)
    residual = _per_stack_element_if_the_svd_fails(_frame_residual_of, families, n_stack)
    return xnp.where(finite_C, residual, xnp.full_like(residual, xnp.nan))
```

**What makes it hard.**
- *Depth*: the formula is at depth 2; the SVD at depth 9 (fv_frame_consistency_residual →
  `_per_stack_element_if_the_svd_fails` → `_frame_residual_of` → `_tt_difference_norm` →
  `_tt_left_orthogonal_form` → `tt_left_orthogonalize` → `_tt_left_step` → `left_svd_pair` → `left_svd` →
  `truncated_svd`). 17 openings.
- *Copies, not all forced.* The comment at `:232-235` says four helpers copy code from modules that cannot be
  imported without a cycle. By the import lists: `_tucker_down_factors` copies
  `t3_orthogonalization._down_orthogonalize_tucker_cores_step`, and `t3_orthogonalization` imports only `linalg`
  and `tt_orthogonalization`, so it **can** be imported (no cycle); `_tt_left_orthogonal_form` re-implements
  `tt_squash_tails` (:270-271) although `tt_operations` is already imported (:22); `_tt_core_direct_sum` is said
  to be the twin of `t3_add`'s TT cores (:308), but it is a different operation: TT addition with a shared mode
  index (block-diagonal in the two bonds only), where `t3_add` is block-diagonal in all three axes
  (`t3_linalg.py:78-86`). It is a genuine mathematical unit with no twin. Only the norm twin
  (`geometry.t3_left_orthogonal_norm_sq`) is forced by the folder order.
- *Guards*: nan/inf zeroing (:336), per-element retry on `LinAlgError` (:368), overflow-safe norm (:275, :286),
  nan for non-finite norms (:357). Each is justified in its docstring by a real failure (numpy SVD raising on nan,
  hanging on inf). They are validation and numerical care, and they wrap the mathematics rather than sit beside it.

**Rewrite sketch.** Keep the guards, outside; let the formula use the library's own steps:

```python
def fv_frame_consistency_residual(frame):
    D, _, L, R = frame
    n_stack = D[0].ndim - 2
    finite_C, (D, L, R) = _zero_stack_elements_that_are_not_finite((D, L, R), n_stack)
    residual = _per_stack_element_if_the_svd_fails(_frame_residual_of, (D, L, R), n_stack)
    return xnp.where(finite_C, residual, nan)

def _frame_residual_of(families):                      # ||T(D,L) - T(D,R)|| / max(1, ||T(D,R)||)
    D, L, R = families
    _, L_D = t3_orthogonalization.t3_down_orthogonalize_tucker_cores((D, L))     # D = R^T Q; R into L
    _, R_D = t3_orthogonalization.t3_down_orthogonalize_tucker_cores((D, R))     # the same factor into R
    x_L = tt_orthogonalization.tt_left_orthogonalize(tt_operations.tt_squash_tails(L_D))
    x_R = tt_orthogonalization.tt_left_orthogonalize(tt_operations.tt_squash_tails(R_D))
    difference = tt_orthogonalization.tt_left_orthogonalize(_tt_direct_sum(x_L, tt_negate(x_R)))
    return _relative_residual(_last_core_norm(difference), _last_core_norm(x_R))
```

(`_tt_direct_sum`, `tt_negate`, `_last_core_norm` stand for the existing `_tt_core_direct_sum` loop, the
first-core negation at :332, and `_tt_left_orthogonal_norm`.)

**Honest cost.** Calling `t3_down_orthogonalize_tucker_cores` twice does each Tucker SVD twice (linear in the
mode sizes; the current split exists to do it once); both calls produce the same factor because the SVD is
deterministic on the same input. The retry wrapper's higher-order shape (a function passed in) stays, since the
retry needs to re-run the whole computation per element. Lines saved are few; what changes is that a reader sees
`t3_down_orthogonalize_tucker_cores` and `tt_squash_tails`, which they already know, instead of
`_tucker_down_factors` and a hand-rolled tail sum. Unsure: whether the joint factoring in `_centers_residual_of`
(:422-426, `Vc` and `D` factored together with scales) can be written with library steps at all; I think not,
and it is the one place here that needs its own code.

---

## 4. Habits

**H1. A mathematical step written again where a named function exists.** Before writing a contraction, look for
the named step: the reader who knows `up_svd`, `down_svd_pair`, `tt_zipper_left_to_right` then reads one word
where today they decode five lines.
Sites: `_down_orthogonalize_tucker_cores_step` / `_up_orthogonalize_tt_cores_step` re-derive
`linalg.down_svd_pair` / `up_svd_pair` (`t3_orthogonalization.py:144`, `:102`; `linalg.py:496`, `:447`);
`t3_inner_product`'s loop re-derives the zipper (`t3_linalg.py:216-221`); `t3m_inplace_fused` and
`_t3m_contract_pair` re-derive the T3-SVD site steps (§3.4); `_tucker_down_factors` is a third copy of the
Tucker down-SVD (`fv_operations.py:237`); `kron_vec` and `kv` are the same function (`t3_operations.py:417`,
`fv_operations.py:1048`).

**H2. A degenerate input handled by a branch at the caller because the function below cannot take it.** When a
branch appears for `d == 1` or an empty chain, ask which lower function rejected the degenerate input, and fix the
formula there or choose a formula with no empty case.
Sites: three `d == 1` branches around the zipper (`t3_linalg.py:737`, `:842`, `:971`; removable, §3.2);
`tv_to_t3`'s four cases (§3.3); `tt_left_orthogonalize`'s empty-scan guard (`tt_orthogonalization.py:90-104`,
forced by `ragged_scan`, `common.py:180-186`); `_tt_squash_tails_uniform`'s `d == 1` branch
(`tt_operations.py:115-118`, forced by building the result with `concatenate([first, middle, last])`; two
in-place slot updates on one array would have no `d == 1` case).

**H3. Two computations in one body, selected by a flag or by the input's form.** One function should compute one
thing; when the second layout or the robust variant needs different steps, the reader is helped when it lives in
a function of its own, even at the cost of repeating the short skeleton.
Sites: `uniform_masks=` in `t3_orthogonal_representations` and `pad_masks=` in `tt_left_orthogonalize` (§3.1);
the `if is_uniform` pairs in `t3_precompute_inner_product_sweep` and the Hessian (`t3_linalg.py:836-841`,
`:849-853`, `:965-970`, `:981-1000`: every contraction written once with `'dC…'` and once in a ragged loop);
`t3_svd`'s `sharing=` dispatch into a different algorithm (§6, D3). The first two are recorded as deliberate in
`docs/contributor/uniform_polymorphism.md`; the third is the subject of round 1's F3.

**H4. One mathematical object computed in two places.** Before computing a recurrence or a factor, check whether
the caller or a sibling already does; two copies drift.
Sites: the orthogonal-representation rank recurrence (`fv_conversions.py:206-215` and `ranks.py:663-674`, both
run in one uniform call; they disagree, §6 D1); the T3 orthogonality check written for a T3
(`t3_orthogonalization.py:34`) and for a frame (`fv_operations.py:191`); B_z Dᵀ computed twice in one frame
transpose (`t3_linalg.py:673`, `:690`); `z`'s tails squashed again in `t3_inner_product_corewise_hessian_from_sweep`
(`:958`) after the sweep squashed them (cheap, but it is the same object re-made per CG matvec).

**H5. Axis letters that change between files.** The library's convention is `name_layout` with the layout in the
letters of the signature comments. In this folder:
- followed and helpful: `fv_operations`'s residual helpers (`G_aib`, `R_xi`, `B_io`, `finite_C`); the Hessian's
  `contract` strings (`'KCazb,Czu->KCaub'`), where the string carries the layout so short names suffice;
- followed in a second style: `Bio`, `Haib`, `U_ab_x`, `Uaxb` (`t3_orthogonalization.py:110-125`) with no
  separator, beside `G0_a_i_b`, `Q0_i_o` (`:319-325`) with separators;
- in conflict: `linalg` names a core's axes `(i, a, j)` (`linalg.py:237`) where the algebra names them `(a, i, b)`;
  `t3_left_svd_tt_core` passes `A0_a_i_b` and names the result `U_i_a_x` (`t3_orthogonalization.py:234-250`),
  then contracts it as `'...iax'` with `i` now the bond. `t3_inner_product` uses `Bx_ai`, `Gx_sat`, `Gy_pbq`
  (`t3_linalg.py:216`), letters chosen for the einsum, not the convention;
- absent: `t3m_*`, `tv_project_dense_onto_tangent_space` (`cur`, `EL`, `keep`, `lead`, `b`).
The uppercase core letters (D U L R B G V H) are followed throughout `tv_operations` and `fv_operations` and are
the single biggest help to matching: `tv_orthogonal_gauge_projection` reads as the paper because its locals are
the paper's letters.

**H6. Mutable working state where a value would do.** `t3m_swap`'s chain is a list of lists edited in place by a
helper that also returns the new center index (`t3_linalg.py:492-511`, `:581-594`); `t3_left/right_svd_tt_core`
build `new_tt_cores = list(...)` and assign into it, which is local and harmless. Only the first is hard to follow.

---

## 5. Models

Three functions a mathematician can match line by line. Docstrings trimmed.

**The T3-SVD sweep**, `t3_svd.py:100-127` (Algorithm 10):

```python
    x = (x[0], tt_operations.tt_squash_tails(x[1]))
    if not assume_orthogonal:
        x = ragged_orth.t3_down_orthogonalize_tucker_cores(x)
        x = (x[0], orth.tt_right_orthogonalize(x[1]))
    G0 = x[1][0]
    _, ss_first, _ = linalg.right_svd(G0)
    all_ss_tucker = []
    all_ss_tt = [ss_first]
    for ii in range(num_cores):
        x, ss_tucker = ragged_orth.t3_down_svd_tt_core(  # SVD between TT core and Tucker core
            x, ii, max_rank=max_tucker_ranks[ii], rtol=rtol, atol=atol)
        all_ss_tucker.append(ss_tucker)
        if ii < num_cores-1:
            x, ss_tt = ragged_orth.t3_left_svd_tt_core(   # SVD between ith and (i+1)th TT core
                x, ii, max_rank=max_tt_ranks[ii+1], rtol=rtol, atol=atol)
        else:
            Gf = x[1][-1]
            _, ss_tt, _ = linalg.left_svd(Gf)
        all_ss_tt.append(ss_tt)
    return x, tuple(all_ss_tucker), tuple(all_ss_tt)
```

**The orthogonal gauge projection**, `tv_operations.py:121-143` (conditions (47)-(48)):

```python
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    tucker_variations, tt_variations = variations
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, variations)))
    new_tt_variations = []
    for H, L in zip(tt_variations[:-1], left_tt_cores[:-1]):
        parallel = xnp.einsum('...iaj,...jk->...iak', L, xnp.einsum('...iaj,...iak->...jk', L, H))
        new_tt_variations.append(H - parallel)
    new_tt_variations.append(tt_variations[-1])
    new_tucker_variations = []
    for V, D in zip(tucker_variations, down_tucker_cores):
        parallel = xnp.einsum('...jk,...ko->...jo', xnp.einsum('...jo,...ko->...jk', V, D), D)
        new_tucker_variations.append(V - parallel)
    gauged = (tuple(new_tucker_variations), tuple(new_tt_variations))
    if shared_data is not None:
        gauged = sharing_module.fv_share_tucker_variations(gauged, shared_data)
    return gauged
```

**The center factors**, `fv_operations.py:838-847`, with the zipper they stand on (`tt_operations.py:161-192`):

```python
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    d = len(down_tucker_cores)
    ZZ = tt_operations.tt_zipper_right_to_left(left_tt_cores, right_tt_cores)   # len=d+1, C+(rLi, rRi)
    centers = tuple(contractions.contract('Caib,Cbc->Caic', left_tt_cores[ii], ZZ[ii + 1])
                    for ii in range(d))
    tucker_factors_T = tuple(contractions.contract('Caxb,Caub->Cxu', up_tt_cores[ii], centers[ii])
                             for ii in range(d))
    bond_factors = tuple(ZZ[ii + 1] for ii in range(d - 1))
    return centers, tucker_factors_T, bond_factors

def _tt_zipper_step(Z, GA_GB):
    xnp, _, _ = get_backend(True, tree_contains_jax((Z, GA_GB)))
    GA, GB = GA_GB
    Z_next = xnp.einsum('...ij,...iak,...jal->...kl', Z, GA, GB)
    return Z_next, (Z,)

def tt_zipper_left_to_right(coresA, coresB):
    is_uniform = is_ndarray(coresA)
    use_jax = tree_contains_jax((coresA, coresB))
    xnp, _, xscan = get_backend(is_uniform, use_jax)
    ss = coresA[0].shape[:-3]
    Z0 = xnp.ones(ss + (coresA[0].shape[-3], coresB[0].shape[-3]))
    Zf, (ZZ_first,) = xscan(_tt_zipper_step, Z0, (coresA, coresB))
    return tuple(ZZ_first) + (Zf,)
```

Also good, not quoted: `t3_add` (`t3_linalg.py:52`, the direct sum as an eight-block `xnp.block`, with arbitrary
tails needing no boundary case), `t3_mult`, `tv_oblique_gauge_projection`, `tv_to_dense`, `tv_retract`,
`tv_corewise_lift` (unshared lines), `t3_left_orthogonalize`.

**What they have in common.**

| | |
|---|---|
| Body length | 5-20 lines of mathematics; no other kind of line except the unpacking and `get_backend`. |
| Locals | the paper's letters (D, U, L, R, H, V, ZZ, centers); or a tuple `x` threaded as "the T3 so far". |
| The sweep | a plain `for ii in range(d)` (or a comprehension over modes), one mathematical step per line, the step a named function one level down. The scan body, where there is one, is the per-core step and nothing else. |
| Helpers | at most two, each a unit with a mathematical name (`t3_down_svd_tt_core`, `tt_zipper_right_to_left`). |
| Validation | none in the body; structural checks are in the frontend or in a separate `_check_*`. |
| Boundary | handled by the general formula (`ZZ[ii + 1]` at the last mode is the boundary ones; `[:-1]` in the gauge) or by one line that names the boundary bond (`ss_tt` at `ii == d-1`). |
| Optional behaviour | appended at the end as a post-pass (`shared_data` in the gauge projection), not interleaved. |
| Comments | say which mathematical step a line is ("SVD between TT core and Tucker core"). |

---

## 6. Deviations from a clean specification

- **D1 (a silent wrong answer).** `ut3_orthogonal_representations(x, squash_tails=False)` on a uniform T3 whose
  boundary bonds are above 1 returns a frame whose base point is not x: the frame's left mask says the left
  boundary rank is 1 (`ranks.py:665`, `:668` force it) while the supercore `L_0` holds real content in slot 1
  (`fv_conversions.py:202-205` keeps the tail when `squash_tails=False`). Checked: `r6_check4.py` prints
  `left mask ranks [1 2 3 1]` and nonzero norm in `L_0`'s slot 1, and the frame's dense tensor differs from x;
  the ragged function is correct on the same input. Cause: H4, the two rank recurrences.
- **D2.** `_t3svd_shared` phase 3 (`t3_svd.py:254-270`): the `len(group) == 1` branch is the k = 1 case of the
  group branch (concatenating one matrix is that matrix). The general branch alone computes the same.
- **D3.** T3-SVD with a partition: an all-singleton partition runs the interlaced sweep; a partition with one real
  group runs the two-phase algorithm for **every** mode (`t3_svd.py:92-98`), so the truncation of an unshared
  mode depends on whether some other modes are grouped. Documented in the docstring (:75-78); a deviation from
  "one operation, one result" all the same.
- **D4.** `t3_rank_adjustment_sweep` writes both directions as explicit loops for the unshared case
  (`t3_svd.py:347-356`) and uses mode reversal for the shared case (:334-338).
- **D5.** `t3_left_svd_tt_core` at the last core and `t3_right_svd_tt_core` at the first push the remainder into
  the boundary tail by summing over it (`t3_orthogonalization.py:246-251`, `:288-294`). With tails this is the
  bond-d step, so it is a real boundary case, reachable from the frontend. `:294` assigns the same element twice
  (`new_tt_cores[ii] = new_tt_cores[ii] = B_x_j_c`).
- **D6.** `t3_orthogonalize_relative_to_tucker_core`'s guards `if len(left_tk) > 0` / `if len(right_tk) > 0`
  (`t3_orthogonalization.py:380`, `:386`) are always true for `0 <= ii < d`; dead.
- **D7.** The orthogonal representation's uniform-without-masks path (the two lambdas, `fv_conversions.py:179-182`)
  has no library caller; the only uniform caller passes masks (`ufv_conversions.py:107-109`). Noted, not an
  argument for removal.
- **D8.** The comment that `_tt_core_direct_sum` is `t3_add`'s twin (`fv_operations.py:308`) is wrong (§3.5);
  `tucker_change_core_shapes`'s docstring says it resizes TT cores (`t3_operations.py:184`).
- **D9.** Unused imports: `tt_orthogonalization.py:15-16` (`t3_operations`, `ut3_operations`),
  `tv_operations.py:25-26` (the same two), `fv_operations.py:23` (`t3_operations`).
- **D10.** `t3_sum` (`t3_operations.py:308-321`) special-cases the last remaining mode and the first mode; with
  d ≥ 1 cores and no empty T3 these are needed (the ones-contracted mode must be absorbed into a neighbour that
  exists). Not removable without allowing an empty chain.
- **D11.** `tv_project_dense_onto_tangent_space` recomputes the right reduction from scratch for every mode
  (`tv_operations.py:430-441`, O(d²) contractions of Z) where a right sweep, as the left one, would compute each
  right interface once. A performance and a readability point: the left half is a sweep, the right half is not.

---

## 7. Not determined

- Whether `contract`'s group solver always places an empty `K` correctly in the strings of §3.2 for every
  stacking the callers use (it did for unstacked and one-axis `K`).
- Whether jax compiles the §3.3 slices and the §3.2 extra zipper step to the same cost as now; no timing was run.
- Whether the uniform twins of the inner-product sweep and the Hessian would follow §3.2 cleanly; I read the
  ragged side and the `'dC…'` branches only.
- Whether `t3m_swap` can be rewritten without the mutable chain at no cost; not attempted.
- Whether D1 is reachable from the optimizers (they squash tails by default); it is reachable from the public
  `ut3_orthogonal_representations` with `squash_tails=False`.
