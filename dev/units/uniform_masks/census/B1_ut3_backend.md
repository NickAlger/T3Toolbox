# B1 census: mask-value uses in the uniform T3 backend (branch graded-messages)

All paths under `t3toolbox/backend/`. Read-only census; nothing run. Categories: ARITH, BRANCH, SHAPE, KEY, HOSTLIB.

READ FIRST. Verdicts describe function BODIES only. Independently of the bodies, every mask argument annotated
`Spec(tags='HOST bool')` is refused by `match_types` if it is a tracer, or any non-numpy array
(`base/type_patterns.py:1829-1836`), and the Spec validator requires a mask Spec to say `HOST bool`
(`type_patterns.py:1260-1261`). So no annotated function accepts a traced mask today. Also "ARITH" code mostly calls
`np.*`, not `xnp.*`, and `use_jax` is usually inferred from the supercores alone; both need mechanical changes.
"Mechanical" below also covers in-place item assignment on masks/ranks (needs `.at[]`).

## algebra/ut3_masking.py

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| ut3_make_masks (33) | rank arrays | BRANCH@58 max rank vs pad, raises; ARITH@60-61 prefix_mask | F(ranks): prefix | REWRITE-EASY | drop validity check; n, r are explicit ints |
| ut3_apply_masks (66) | tkm, ttm | ARITH@100,104 einsum with masks (shape_mask@96 from static shape) | NO | TRACEABLE | use_jax from supercores only (@92) |
| ut3_end_slots (109) | end_mask C+(r,) | ARITH@120,125-126; BRANCH@121 counts differ, raises; SHAPE@124 k=int(count); SHAPE@126 arange(k) builds C+(k,r); HOSTLIB@123 message | F(MASKS): 0/1 selection matrix (float) | HOST-ONLY | output axis is the leg's real length |
| ut3_boundary_vector (130) | end_mask | ARITH@147 mask.astype ('ones'); SHAPE@148 via ut3_end_slots (array boundary); BRANCH@150 length vs k; HOSTLIB@151-153 | F(MASKS): padded C+(r,) | REWRITE-EASY | output shape is padded; k also available as boundary.shape[-1]; loses the length check. 'open'@145 reads no mask |
| _real_slots_first (159) | tkm, ttm | BRANCH@192 early return if already prefix; ARITH@195-197 argsort; ARITH@198 in-place end rows; ARITH@199-203 take_along_axis | F(MASKS): sorted to prefix | REWRITE-EASY | stable argsort is the identity on prefix masks, so the branch is only a shortcut |

## algebra/ut3_constructors.py

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| _broadcast_ranks (40) | user rank spec | SHAPE-free; int(arr)@54; BRANCH@53-59 on array shape (static) | NO (ranks) | HOST-ONLY | np.asarray of a user rank spec |
| _ut3_constant (63) | ranks | SHAPE@100-101 pads n,r = max rank; SHAPE@103-110 array shapes; BRANCH via make_masks@116; ARITH@118 | F(ranks): prefix | HOST-ONLY | padded widths come from rank values; no explicit pad argument |
| ut3_zeros (122) | ranks | delegates @150 | F(ranks) | HOST-ONLY | inherits _ut3_constant |
| ut3_ones (153) | none | delegates @174, ranks literal 1 | F(static) | TRACEABLE | nothing traced to begin with |
| ut3_corewise_randn (177) | ranks | delegates @205 | F(ranks) | HOST-ONLY | inherits _ut3_constant |
| ut3_save (208) | masks | HOSTLIB@232-236 np.savez (via common.py:559-562) | NO | HOST-ONLY | file IO |
| ut3_load (239) | from file | HOSTLIB@260 np.load; ARITH@266 asarray bool | SAME as saved | HOST-ONLY | always numpy masks |

## algebra/ut3_conversions.py

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| t3_to_ut3 (31) | none (ranks from core shapes @68-69) | SHAPE@72-73 pads from max rank (static, from shapes); BRANCH@74 require_pads_cover (static) | F(core shapes): prefix | TRACEABLE | mask values derive from array shapes, never from traced values |
| ut3_to_dense (91) | tkm, ttm | ARITH@133; SHAPE/BRANCH@135-136 boundary vectors; SHAPE@141 slices use static `shape`, not masks; SHAPE@144-148 ut3_end_slots for open legs | NO | HOST-ONLY | only because of open legs (output axis = real length); default 'ones' path is arithmetic only |
| ut3_corewise_from_t3 (152) | tkm, ttm | ARITH@200-201 sums; BRANCH@204 counts vs direction shapes, raises; HOSTLIB@205-208 tolist; ARITH@212-222 broadcast, cumsum, where, take_along_axis | NO | REWRITE-EASY | drop check; pads N,n,r@197 are x's static widths |
| ut3_to_t3 (226) | tkm, ttm | SHAPE@263-270 boolean indexing by each mask; stack recursion@274 (static trip count) | NO (ragged cores) | HOST-ONLY | conversion to ragged |

## algebra/ut3_operations.py

(ut3_leaf_structure:37, _first_data_leaf:49, _widen_modes:346, tree_depth_of_tree_over_leaf:524 use no mask values.)

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| ut3_squash_tails (70) | tkm, ttm | ARITH@109; SHAPE/BRANCH@110-111 boundary vectors (array boundaries); ARITH@114-116 concatenate one-slot end rows | F(MASKS): closed ends become slot 0 | REWRITE-EASY | inherits ut3_boundary_vector |
| ut3_corewise_add (120) | tkm, ttm | ARITH@173-174 reshape, broadcast over K | SAME (broadcast over K) | TRACEABLE | |
| ut3_pushforward (178) | tkm, ttm | ARITH@241-247 broadcast, zeros_like, concatenate | F(MASKS): doubled, gappy | TRACEABLE | |
| ut3_pad_ranks (250) | tkm, ttm | ARITH@295-296 np.pad to explicit n,r (branches@287,289 static) | F(MASKS): padded False | TRACEABLE | |
| ut3_segment (300) | tkm, ttm | ARITH@343 slice by static start/stop | F(MASKS): slice | TRACEABLE | |
| ut3_concatenate (360) | tkm, ttm | ARITH@395 pad; KEY+BRANCH@398 np.array_equal of seam masks, raises; HOSTLIB@399-401; ARITH@405-406 | F(MASKS): concatenated | REWRITE-EASY | drop the seam check (no traced replacement without checkify) |
| ut3_reverse (410) | tkm, ttm | ARITH@441 reverse mode axis | F(MASKS): reversed | TRACEABLE | |
| ut3_unstack (444) | tkm, ttm | ARITH@468 stacking.unstack | F(MASKS): sliced | TRACEABLE | stacking on traced bools not checked |
| ut3_stack (477) | tkm, ttm per leaf | ARITH@513-520 stacking.stack (separate call @520 keeps masks numpy) | F(MASKS): stacked | TRACEABLE | branch@503 is on shape ints |

## algebra/ut3_orthogonalization.py

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| ut3_orthogonality_residual (31) | tkm, ttm | ARITH@61,66,72,77 (branch@67 on d, static) | NO | TRACEABLE | |
| _left_orthogonalized_tt_ranks (89) | ranks | ARITH@94-98 minimum recurrence, loop over d | NO (ranks) | TRACEABLE | |
| _right_orthogonalized_tt_ranks (101) | ranks | ARITH@106-111 | NO (ranks) | TRACEABLE | |
| _tt_left_sweep_pad_masks (114) | bond, mid masks; ranks | ARITH@140-145 prefix_mask, outer &, reshape, stack (branch@135 on d) | F(MASKS) | TRACEABLE | |
| down_orthogonalize_tucker_supercores (148) | row/col/out masks | ARITH@175-177 pad_safe_svd, multiply (branches @172,176 are `is None`) | NO | TRACEABLE | |
| ut3_down_orthogonalize_tucker_cores (184) | tkm | ARITH@218,226,230-233 sum, minimum, prefix_mask at static widths | F(MASKS): Tucker prefix of min(count,N) | TRACEABLE | |
| up_orthogonalize_tt_supercores (237) | row/col/out masks | ARITH@263-265 | NO | TRACEABLE | |
| ut3_up_orthogonalize_tt_cores (273) | tkm, ttm | ARITH@304,309-318 sum, product, outer &, prefix_mask | F(MASKS): Tucker prefix | TRACEABLE | |
| _rebased_bond_masks (322) | ttm, ranks | ARITH@329-330 prefix_mask, in-place end rows | F(MASKS): interior prefix, ends kept | TRACEABLE | mechanical |
| ut3_left_orthogonalize_tt_cores (334) | tkm, ttm | ARITH@367,369-371 | F(MASKS) | TRACEABLE | |
| ut3_right_orthogonalize_tt_cores (375) | tkm, ttm | ARITH@408,410-414 reversed masks | F(MASKS) | TRACEABLE | |

## algebra/tt_orthogonalization.py (pad_masks path)

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| _tt_left_step_pad_safe (40) | row/col/out, per step | ARITH@67-68 pad_safe_svd, multiply | NO | TRACEABLE | |
| tt_left_orthogonalize (73) | pad_masks | ARITH@111-113 masks as scan xs (branches @103,108 are `is None`) | NO | TRACEABLE | |
| tt_right_orthogonalize (137) | pad_masks | passthrough @158-160 | NO | TRACEABLE | |

## algebra/ut3_svd.py

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| _cap_ranks (31) | current ranks; static caps | ARITH@48-50 (branch@45 static shape) | NO (ranks) | TRACEABLE | caps are caller ints/arrays |
| ut3svd (53) | tkm, ttm | KEY+BRANCH@122 group masks equal (sharing only; sharing.py:959-965); BRANCH@123 _real_slots_first; ARITH@124,140-142; BRANCH@144,167 make_masks check; ARITH@149-159 raw sweep ranks (group equality BRANCH inside); SHAPE@163-166 n2,r2 = int(max rank), slice supercores; SHAPE@168-169 slice masks, spectra; ARITH@173-174 | F(MASKS) + static caps: prefix | REWRITE-HARD | output padded widths are the max of the ranks |
| ut3_rank_adjustment_sweep (178) | tkm, ttm | KEY+BRANCH@229; BRANCH@230; BRANCH@231 np.any(n_i > N_i) decides whether to down-orthogonalize; then _reduce_left_to_right | F(MASKS): prefix | REWRITE-HARD | inherits the shrink; @231 changes which sweep runs |
| _reduce_left_to_right (242) | tkm, ttm | ARITH@276,288; ARITH@289 raw sweep ranks (group check inside); BRANCH@291,305 make_masks check; SHAPE@301-305 int(max rank), slice, masks at (n2,r2) | F(MASKS): prefix | REWRITE-HARD | same shrink |
| _ut3svd_step (309) | frame_mask, tt_mask_i | ARITH@342-344,351-353 | NO | TRACEABLE | |
| _ut3svd_step_pad_safe (360) | + row1,col1,row2,col2 | ARITH@395,400-402,408-411 | NO | TRACEABLE | |
| _raw_sweep_step_masks (418) | tkm, ttm, caps | ARITH@444-465 sum, minimum, products, prefix_mask; in-place rr@449 (loop over d; branch@446 static flag) | F(MASKS) | TRACEABLE | mechanical |
| ut3svd_supercores (468) | cap masks, content masks | ARITH@525,537-544,555,562-567 | NO (cores, spectra) | TRACEABLE | |
| _ut3svd_shared_step (576) | tt_mask_i | ARITH@601-603 | NO | TRACEABLE | |
| _ut3svd_shared_step_pad_safe (610) | tt_mask_i,row1,col1 | ARITH@637-640 | NO | TRACEABLE | |
| _ut3svd_shared_supercores (647) | cap masks, content masks | BRANCH@695 require_concrete_masks (explicit refusal of tracers); ARITH@713-747 rank recurrences, kron masks, in-place rr@721; ARITH@757-764,776,783-787,795-799,813-823,836-844 (loops over static `groups`) | NO (cores, spectra) | REWRITE-EASY | delete guard @695 |

## algebra/ut3_linalg.py

(_ut3_inner_product_step:347 uses no masks.)

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| ut3_even_out (49) | x masks | ARITH@78 | SAME | TRACEABLE | |
| ut3_scale (88) | x masks | passthrough only | SAME | TRACEABLE | |
| ut3_add (131) | x,y masks | ARITH@174-175; BRANCH@176 via _share_boundary_legs | F(MASKS): concatenated, ends shared | REWRITE-EASY | |
| _share_boundary_legs (180) | tt mask, end masks | ARITH@196 sums; BRANCH@197 leg sizes differ, raises; HOSTLIB@198-199; ARITH@200-207 zipper 'open' matrix (widths static @201); ARITH@210-213 in-place end rows | F(MASKS) | REWRITE-EASY | drop check; a mismatch would then be silent. xnp from tt only (@193) |
| ut3_direct_sum (217) | x,y masks | ARITH@280-281 concatenate | F(MASKS): concatenated, gappy | TRACEABLE | |
| ut3_sum_stack (285) | masks | ARITH@340,344 transpose/reshape; BRANCH via _share_boundary_legs@341-343 | F(MASKS) | REWRITE-EASY | output widths k*n, k*r from static stack |
| ut3_zipper_boundary (365) | mask_x, mask_y | 'open': ARITH@391,395-397; BRANCH@392 sizes differ, raises; HOSTLIB@393-394. array: SHAPE@399 ut3_end_slots; BRANCH@401 shape vs real lengths. 'ones': ARITH@407-409 | F(MASKS): padded matrix | REWRITE-EASY | array path: k's available from boundary.shape[-2:]. 'open' returns a host array today |
| ut3_inner_product (412) | x,y masks | ARITH@456-457; BRANCH/SHAPE@465-466 zipper boundary | NO | REWRITE-EASY | inherits |
| ut3_norm_orthogonalized (472) | x masks | ARITH@499 | NO | TRACEABLE | |
| _ut3_left_orthogonalized (506) | masks | ARITH via @538-539 | F(MASKS) | TRACEABLE | |
| _norm_value (556) | masks | via @570 | NO | TRACEABLE | |
| _inner_value (573) | masks | via @599 'open','open' (BRANCH@392) | NO | REWRITE-EASY | |
| _norm_jax (602) | masks | masks CAPTURED BY CLOSURE in a jax.custom_jvp @610-624 | NO | REWRITE-EASY | custom_jvp cannot close over tracers: pass masks as arguments |
| _inner_jax (627) | masks_x, masks_y | same closure capture @639-654; 'open' checks inside | NO | REWRITE-EASY | same |
| ut3_norm (657) | masks | BRANCH@685 squash_tails; closure @692; ARITH@689-690 | NO | REWRITE-EASY | |
| _absorb_boundary_matrices (696) | x,y bond masks | ARITH@704-705 copy; BRANCH/SHAPE@707,711 zipper boundary; ARITH@709,713 in-place end rows (early return@699 on str) | F(MASKS): x ends become y's | REWRITE-EASY | |
| ut3_inner (717) | masks | BRANCH@761-763 absorb and squash; 'open' checks; closure @767 | NO | REWRITE-EASY | |
| _masked_core_pair (776) | masks | ARITH@793 | NO | TRACEABLE | |
| _masked_directions (796) | theta masks | ARITH@817 | NO | TRACEABLE | |
| _corewise_inputs (820) | z, theta masks | ARITH@865,870; BRANCH/SHAPE@871-872 zipper boundary (non-'ones' only) | NO | REWRITE-EASY | default 'ones' path is ARITH only |
| _cut_to (880) | theta masks | ARITH@903 (r@901 is a static width) | NO | TRACEABLE | |
| ut3_inner_product_corewise_transpose (906) | z, theta masks | BRANCH@950 via _corewise_inputs; ARITH@953 | NO | REWRITE-EASY | inherits |
| ut3_precompute_inner_product_sweep (956) | z, theta masks | BRANCH@1021 via _corewise_inputs | NO | REWRITE-EASY | inherits |
| ut3_inner_product_corewise_hessian_from_sweep (1025) | theta masks | ARITH@1128,1135 (branch@1130 on static widths) | NO | TRACEABLE | |
| ut3_inner_product_corewise_hessian (1138) | z, theta masks | @1182-1183 delegates | NO | REWRITE-EASY | inherits |

## algebra/ranks.py (ranks only, no masks; none has F(MASKS))

(normalize_max_ranks:38, t3_ranks:59 read only static specs/shapes.)

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| compute_minimal_ranks (83) | ranks | ARITH@162-197 (loops over d, groups); BRANCH@152 group ranks equal; SHAPE-free int()@200-201 (sequence input only) | NO (ranks) | REWRITE-EASY | has use_jax=; spec tag is 'int', not HOST |
| manifold_ranks (209) | ranks | BRANCH@250 minimal?, warns, returns input or reduced; HOSTLIB@252-254 | NO | REWRITE-EASY | HOST int specs |
| oversampled_ranks (259) | ranks | ARITH@360-363 (np.asarray@354-355); int@344, tuples@348-352 for sequences | NO | TRACEABLE | pass use_jax; HOST return specs |
| _edge_condition_number (366) / edge_condition_numbers (381) | singular values | F(DATA) host floats, BRANCH@370,374,376 | NO | HOST-ONLY | not mask code |
| _grow_capped_edges (402) / compute_continuation_ranks (449) | spectra and their lengths | RANKS FROM DATA VALUES (F(DATA)): thresholds@571-572, sort@431, BRANCH@443,555,593 | NO (int ranks) | HOST-ONLY | ragged layer, between solves |
| compute_raw_sweep_ranks (607) | ranks, caps | ARITH@691-717; BRANCH@682 group equality; int()@720 (sequences) | NO | REWRITE-EASY | has use_jax=; in-place list updates only |
| compute_orthogonal_representation_ranks (724) | ranks | ARITH@783-802 (np; use_jax not read) | NO | TRACEABLE | int()@800 for sequences |
| compute_manifold_dim (804) | int rank sequences | int()@853 | NO | HOST-ONLY | returns a Python int |
| has_minimal_ranks (856) | ranks | ARITH@883-889 (in-place tied@887) | NO (bool C) | TRACEABLE | HOST bool return spec |
| frame_has_minimal_ranks (892) | int rank sequences | BRANCH@917-924, int()/bool@927-930 | NO | HOST-ONLY | returns a Python bool |

## base/linalg.py

(Nothing above line 588 mentions masks; filtered_reciprocal, damped_pseudo_inverse, pinned_completion, pinned_leading_columns take none.)

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| pad_safe_svd (601) | row_mask, col_mask | ARITH@712-757 broadcast, where, argsort, take_along_axis, sum, minimum (branch@707 on static N<M) | NO | TRACEABLE | documented as accepting traced masks (@631-633); no HOST tag |
| pad_safe_pinned_completion (1021) | pinned, seed, row masks | BRANCH@1082 require_concrete_masks; BRANCH@1090 too many seeds, raises; ARITH@1087-1111 np argsort, cumsum, where, take_along_axis (branch@1094 static) | NO | REWRITE-EASY | drop guard and check; docstring says masks may not be traced |

## base/common.py

| function (line) | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| readonly_mask_copies (593) | masks | HOSTLIB@600-601 np.array, setflags | SAME (copy) | HOST-ONLY | feeds value-hashed keys |
| ValueHashedMasks (666) | self.data masks | KEY@689-699 tobytes, hash, eq | NO | HOST-ONLY | jit aux key |
| ValueHashedFields._value_key (724) | array fields | KEY@727-728; raises on non-numpy arrays @729-732 | NO | HOST-ONLY | jit aux key |
| _is_static_leaf (790) | any leaf | KEY@799 numpy bool is static; jax bool is dynamic | NO | REWRITE-EASY | classification rule by array type |
| partition_static (802) / rebuild_static (831) | data tuples | KEY@822-828 numpy masks go into aux_data | SAME | REWRITE-EASY | follows _is_static_leaf |
| require_concrete_masks (850) | masks | BRANCH@867-873 raises on tracer | NO | REWRITE-EASY | the guard itself; removed or relaxed |
| prefix_mask (876) | ranks | ARITH@907 arange(pad) < ranks | F(ranks) | TRACEABLE | np, not xnp; no match_types call |
| require_pads_cover (910) | max rank ints | BRANCH@924 raises | NO | REWRITE-EASY | validity check |
| _supercore_real_slots (929) | masks via statics | ARITH@938 apply_masks on np.ones; HOSTLIB@939 np.asarray | F(MASKS): elementwise supercore masks | REWRITE-EASY | forced numpy "also under jit"; host-only as written |
| _select_real_slots (942) | masks via statics | ARITH@950-951 where | NO | REWRITE-EASY | inherits |

## Totals (table rows; a few rows cover two closely tied functions)

| TRACEABLE | REWRITE-EASY | REWRITE-HARD | HOST-ONLY | rows |
|---|---|---|---|---|
| 46 | 32 | 3 | 16 | 97 |

ranks.py rows (10) are rank arithmetic without masks and are included.

## Hard cases

### REWRITE-HARD
All three are one thing: the output padded widths are the maximum real rank. A fixed-shape version is easy to write
(do not slice; keep the input widths n, r), and the real entries would be the same. What changes is the documented
output shape, which callers may rely on. Callers outside the listed files: not checked.

- **ut3svd** (ut3_svd.py:163-169). n2 = int(max(raw_tucker)), r2 = int(max(raw_tt)) slice supercores, masks and
  spectra. Reached by the uniform T3-SVD (frontend t3svd on uniform objects; frontend not read).
- **_reduce_left_to_right** (ut3_svd.py:301-305). Same shrink.
- **ut3_rank_adjustment_sweep** (ut3_svd.py:231-238). Calls the above, and @231 chooses by value whether to run a
  down-orthogonalization first (needed only if some n_i > N_i). Running it unconditionally gives the same tensor in a
  rotated Tucker basis, at the same static widths min(N,n) that the sweep produces.

### HOST-ONLY
- **ut3_end_slots** (ut3_masking.py:124-126). Returns C+(k,r) with k the leg's real length. Reached by open boundary
  legs (to_dense), array boundary vectors/matrices (squash_tails, norm, inner), and sampling_variables.py
  (1676,1715,1757,1872; not read).
- **ut3_to_dense** (ut3_conversions.py:143-148). An open leg becomes a dense axis of the real length. With 'ones' or
  vectors the output shape is static.
- **ut3_to_t3** (ut3_conversions.py:263-270). Boolean indexing to ragged cores; reached by to_t3.
- **_broadcast_ranks / _ut3_constant / ut3_zeros / ut3_corewise_randn** (ut3_constructors.py:52-101). Pads are the
  maximum requested rank. Takes ranks, not masks.
- **ut3_save / ut3_load** (ut3_constructors.py:232-268). npz IO.
- **readonly_mask_copies, ValueHashedMasks, ValueHashedFields** (common.py:593-735). Masks by content as compile keys.
- **compute_continuation_ranks, _grow_capped_edges, edge_condition_numbers** (ranks.py:366-604). Ranks from singular
  values; ragged, host.
- **compute_manifold_dim, frame_has_minimal_ranks** (ranks.py:804-930). Return Python scalars.

## Rank arithmetic

Every recurrence applies a minimum after each product; no cumulative product over modes exists in these files. With
real ranks bounded by the pads n, r (and group size g <= d), the largest products are r*r, r*n, d*r*r. int32
overflow would need r or n near 46000, except compute_manifold_dim (triple product).

| where | formula | loop over modes | largest product |
|---|---|---|---|
| ut3_orthogonalization.py:94-96 | q[i+1]=min(q[i] n[i], r[i+1]) | yes | r n |
| ut3_orthogonalization.py:108-109 | min(n[i] q[i+1], r[i]) | yes | n r |
| ut3_orthogonalization.py:226 | min(count, N[i]) | no (vectorized) | none |
| ut3_orthogonalization.py:310 | min(n_i, r_i r_{i+1}) | no | r^2 |
| ut3_svd.py:448-449 | min(rr[i], n0[i] rr[i+1]) | yes | n r |
| ut3_svd.py:460,464 | nS=min(n0, rin rr, cap); rin=min(rin nS, rr, cap) | yes | r^2, r n |
| ut3_svd.py:720-721,725-726,732-734 | bond rounding and lossless sweeps | yes | n r |
| ut3_svd.py:738-739 | cols_g = sum r2[i] r2[i+1]; n_g=min(n0, cols_g, cap) | over groups | g r^2 |
| ut3_svd.py:742-744 | min(r4[i+1], r4[i] n3[i]) | yes | r n |
| ranks.py:164-169 | min(rL, n rR), right to left | yes | input n*r (unclipped user ranks) |
| ranks.py:172-179 | min(n, rL rR); min(rR, rL n) | yes | input r^2, r n |
| ranks.py:187-197 | group ceiling sum min(N, rL rR) | yes | r^2 before the min |
| ranks.py:695-716 | raw sweep, four phases | yes | as ut3_svd |
| ranks.py:790-798 | orthogonal representation ranks | yes | r n, r^2 |
| ranks.py:836-851 | manifold dim: rL n rR, (N-n) n | yes | r^2 n (Python ints from the tuples of compute_minimal_ranks) |
| ranks.py:919,929-930 | int(a)*int(b) | yes | Python ints |

## Prefix assumption

Assumes or enforces prefix:
- ut3_make_masks produces prefixes (ut3_masking.py:60-61); hence _ut3_constant, t3_to_ut3, ut3_load-of-such.
- _real_slots_first moves real slots to the front (ut3_masking.py:159-203); called by ut3svd (ut3_svd.py:123),
  ut3_rank_adjustment_sweep (:230), and, outside these files, ufv_conversions.py:130 (ends=False), fitting.py:1874.
- _tt_left_sweep_pad_masks models re-based bonds as prefixes (ut3_orthogonalization.py:140,144); step 0 and the col
  masks read the actual masks (gaps allowed).
- Sweeps emit prefixes: Tucker (ut3_orthogonalization.py:233,318), interior bonds (:329-330).
- _raw_sweep_step_masks builds prefix content masks from counts (ut3_svd.py:455-463): assumes the prefix the caller set.
- ut3svd_supercores: cap masks documented "prefix" (ut3_svd.py:479), not enforced; content masks used as given at :537.
- _ut3svd_shared_supercores: "an end mask must be a prefix" (:686), not enforced; prefix_mask at :722,729-731,759,795,813-814,840.
- _reduce_left_to_right: "the boundary legs a prefix" (:257), not enforced.
- ut3_squash_tails closed end = slot 0 (ut3_operations.py:114-116).
- Physical mode mask is a prefix from `shape` (ut3_masking.py:96; ut3_conversions.py:141,263). Not a rank mask.

Produces gappy masks:
- ut3_direct_sum (ut3_linalg.py:280-281); ut3_add, ut3_sum_stack (:340-344), with end rows rewritten by
  _share_boundary_legs (:210-213, first chain's end mask, itself possibly gappy).
- ut3_pushforward (ut3_operations.py:243-247).
- ut3_concatenate / ut3_segment / ut3_pad_ranks / ut3_stack / ut3_reverse carry gaps through.
- Any hand-built or loaded mask.

## Value-dependent OUTPUT padded sizes

| where | size from |
|---|---|
| ut3_svd.py:163-169 (ut3svd) | max of rank counts derived from masks and caps |
| ut3_svd.py:301-305 (_reduce_left_to_right) | same |
| ut3_constructors.py:100-101 | max of user-requested ranks (not masks) |
| ut3_masking.py:124-126 | real length of an end mask |
| ut3_conversions.py:144-148 | real length of an open leg (dense axis) |
| ut3_conversions.py:263-269 | real ranks (ragged core shapes) |

From static shapes only, not mask values: t3_to_ut3 (ut3_conversions.py:72-73, core shapes); the sweeps' min(N,n),
min(r r, n) (ut3_orthogonalization.py:231,316); ut3_direct_sum, ut3_sum_stack, ut3_concatenate, ut3_add widths.

## Surprising

1. The blocker shared by every function is match_types, not the bodies: HOST tags refuse tracers and concrete jax
   arrays. ut3_apply_masks has no require_concrete_masks call, so the refusal its docstring (ut3_masking.py:85) claims
   comes from match_types. Explicit require_concrete_masks calls in scope: ut3_svd.py:695, linalg.py:1082 (others in
   sampling_variables.py:2383,3396, not read).
2. No mask produced in these files depends on numerical array values (no F(DATA) for masks). Output masks are
   functions of input masks, static shapes and caller-given caps. Only the ragged rank continuation (ranks.py:449)
   derives ranks from spectra.
3. jax.custom_jvp closures capture the masks (ut3_linalg.py:610-624, 639-654).
4. pad_safe_svd is already written for traced masks; pad_safe_pinned_completion is written for host masks only.
5. Backend choice ignores the masks (e.g. ut3_masking.py:92, ut3_linalg.py:193): traced masks with numpy
   supercores would reach np functions.
6. A doctest pins that tracing the masks raises TypeError (ut3_conversions.py:128-130).
7. Value checks that would be lost under tracing, where a violation would then give a wrong answer quietly: leg-size
   agreement (ut3_linalg.py:197,392), seam equality (ut3_operations.py:398), sharing-group mask equality
   (sharing.py:961), seed count (linalg.py:1090), pad coverage (common.py:924).

## Not read / not checked
- t3_orthogonalization.py, t3_svd.py: not read in full; grep shows no occurrence of "mask", and no ut3 file listed
  here imports them.
- base/linalg.py before line 588 and base/common.py before line 540: grep only.
- stacking.py behavior on traced bool masks; frontend; sampling; ufv/utv; optimization; experimental: not in scope.
- sharing.py: only _validate_group_tucker_rank_masks (954-964).
