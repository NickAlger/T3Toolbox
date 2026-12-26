# Census B2: mask values in the frame / tangent backend (branch graded-messages)

Read-only census, nothing run. Paths are under `t3toolbox/`. Line numbers are of the files as read today.
Files abbreviated: ufvm = backend/algebra/ufv_masking.py, ufvc = ufv_conversions.py, ufvo = ufv_operations.py,
utvo = utv_operations.py, uaf = uniform_augmented_frames.py, sh = sharing.py, fvc = fv_conversions.py.
Docstrings were skipped in utv_operations.py, uniform_augmented_frames.py, sharing.py, weights_backend.py and helper
files (code lines read; comments skipped); ufv_masking / ufv_conversions / ufv_operations were read whole.
weights_backend.py: only functions that take or make masks were read. stacking.py has no mask code (generic tree stacking).

## Three things that block EVERY function, before its own code (not counted in the verdicts)

| # | fact | where |
|---|---|---|
| G1 | `match_types` refuses a traced value for any `tags='HOST ...'` spec; every uniform mask is declared `HOST bool`. | backend/base/type_patterns.py:1829-1832 |
| G2 | `match_types` reads mask VALUES: masks of one name must be equal (`np.array_equal`), and a mask's largest row sum must equal the stated rank size. It raises otherwise. So every function with two like-named masks does a value BRANCH. | type_patterns.py:2257-2294 (`_bind_masks`), called at 2432 |
| G3 | The matcher's result cache is keyed on mask bytes (`value.tobytes()`). Also, the signature properties 'prefix masks' / 'minimal ranks' are read from mask values. | type_patterns.py:2532-2539; 1121-1175, 2669 |

"ARITH" below means fixed-shape array arithmetic. Most of it is written with `np.` (and `get_backend` infers jax from the
DATA only, not the masks), so it would need `xnp` and the masks in the inference; that is not counted as a BRANCH.
`match_types` comparisons (G2) are not repeated per row. Verdicts judge the function's own code plus the callees named.

## ufv_masking.py

| function | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| ufv_coordinate_masks (ufvm:30) | 4 frame masks | ARITH@51 slice off end bond | F(MASKS): gauge shift | TRACEABLE | |
| ufv_corewise_coordinate_masks (ufvm:54) | point's 2 | ARITH@70 repeat and shift | F(MASKS) | TRACEABLE | |
| ufv_frame_widths (ufvm:73) | none (ints N,n,r) | none (min@94 on ints) | NO | TRACEABLE | a width source, see section 3 |
| ufv_make_frame_masks (ufvm:97) | none (ranks) | BRANCH@128-129 pad-covers check (`int(np.max)`); ARITH@130-133 prefix_mask (`arange<rank`, common.py:907) | F(ranks): prefix | REWRITE-EASY | drop the check |
| ufv_apply_frame_masks (ufvm:137) | 4 | ARITH@175-189 reshape and multiply | NO | TRACEABLE | shape_mask@175 is from static `shape`; declared HOST (G1) |
| ufv_apply_coordinates_masks (ufvm:197) | 4 | ARITH@229-240 multiply | NO | TRACEABLE | same |
| ufv_coordinate_masks_over_stack (ufvm:248) | 4 | ARITH@270 delegate | F(MASKS): shift, broadcast K | TRACEABLE | |
| _masks_over_stack (ufvm:273) | m masks | ARITH@288-289 broadcast (`np.broadcast_to`); shape check@285 is shapes only | F(MASKS) | TRACEABLE | |

## ufv_conversions.py

| function | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| _broadcast_ranks_over_stack (ufvc:52) | none (ragged ranks) | np stack of shape-ranks@58-59 | NO | TRACEABLE | ranks come from shapes |
| ut3_orthogonal_representations (ufvc:62) | tucker, tt | BRANCH@130 via `_real_slots_first` (ut3_masking.py:192 early return); ARITH@132 apply; ARITH@138-140 pad-safe sweep (but see t3_orthogonal_representations); ARITH@142-143 sums, rank minima; BRANCH@146 via make_frame_masks check; ARITH@147-148 copy and in-place set of boundary rows | F(MASKS): prefix masks of the rep ranks, boundary rows = input's | REWRITE-EASY | drop early return and check; `lm[0]=...`@148 needs `.at[]`; callee ranks.compute_orthogonal_representation_ranks is np-only |
| ut3_corewise_frame (ufvc:154) | tucker, tt | ARITH@194-195 passthrough | SAME (doubled) | TRACEABLE | |
| ut3frame_to_t3frame (ufvc:198) | 4 | SHAPE@234-239 `np.argwhere`; SHAPE@242-245 index by it; loop@249-256 over stack | NO | HOST-ONLY | ragged output |
| t3frame_to_ut3frame (ufvc:260) | none | ranks from core shapes@306; require_pads_cover@313; masks@321-327 | F(shapes): prefix | TRACEABLE | no mask input |
| ut3coordinates_to_t3coordinates (ufvc:331) | 4 coordinate | SHAPE@364-371 `np.argwhere` and indexing | NO | HOST-ONLY | ragged output |
| ut3tangent_to_t3tangent (ufvc:494) | 4 | ARITH@523 over K; SHAPE@524 via the two above | NO | HOST-ONLY | |

(t3coordinates_to_ut3coordinates, t3tangent_to_ut3tangent: no mask inputs, widths from shapes@414-418.)

## fv_conversions.py (`uniform_masks=` path)

| function | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| t3_orthogonal_representations (fvc:172) | (shape, tkm, ttm) | ARITH@237-243 copy, sums, rank minima, prefix_mask, stack; ARITH@253-276 masks into pad-safe SVD sweeps; ARITH@285-289 outer-and of masks; ARITH@298-302 end-core masks; loops over d (ut3_orthogonalization.py:139) | NO | TRACEABLE | np@237-243; prefix_mask widths@256-257 from shapes. Its callee `_end_core` is below. `linalg.pad_safe_svd` is all xnp (linalg.py:701-758) |
| _end_core (fvc:122) | (rows, cols, out) | ARITH@156 cumsum one-hot; ARITH@157-162; BRANCH@163-165 `np.all(size_one)` early return | NO | REWRITE-EASY | optimization only: the `where`@168 already gives the same choice |

## sharing.py (uniform parts)

| function | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| _validate_group_tucker_rank_masks (sh:954) | tucker | BRANCH@961 `np.array_equal` then raise | NO | REWRITE-EASY | pure validity check |
| ut3_tie_tucker_factors (sh:~377) | masks (passed through) | BRANCH@451 check | SAME | REWRITE-EASY | drop check; averaging ignores masks |
| ut3_sharing_residual (sh:967) | masks | BRANCH@1010 check; ARITH@1012 apply | NO | REWRITE-EASY | the zero guards@1025-1027 are on data |
| ut3_tucker_factors_shared (sh:1033) | masks | via residual@1054 | NO | REWRITE-EASY | |
| ufv_shared_frame_data (sh:1057) | frame 4 | BRANCH@1098 check; ARITH@1099-1101 apply | NO (SharedFrameData holds no masks; row_splits from padded shapes) | REWRITE-EASY | |
| ufv_share_tucker_coordinates (sh:1105) | coordinate 4 | ARITH@1133,1137 apply | NO | TRACEABLE | does not check group mask equality |
| ufv_share_tucker_coordinates_corewise (sh:1140) | 4 | BRANCH@1165 check; ARITH@1166 | NO | REWRITE-EASY | |
| ufv_tied_coordinates_residual (sh:1173) | 4 | ARITH@1196-1197 | NO | TRACEABLE | |

## ufv_operations.py

| function | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| ufv_unstack_axes / ufv_unstack (ufvo:129, 186) | 4 | ARITH@143 index along stack axes | SAME (sliced) | TRACEABLE | |
| ufv_stack_axes / ufv_stack (ufvo:152, 199) | 4 | ARITH@176-182 stack | F(MASKS): stack | TRACEABLE | separate call "so masks stay np"@181-182; `shape` compared@171 (ints) |
| ufv_coordinates_sum_stack (ufvo:207) | 4 | ARITH@252 apply; ARITH@255 `np.any` over stack axes (OR) | F(MASKS): OR | TRACEABLE | axis check@247 is on shapes |
| ufv_frame_reverse (ufvo:259) | 4 | ARITH@308 flip, swap L/R | F(MASKS): permute | TRACEABLE | |
| ufv_squash_tails (ufvo:329) | 4 | ARITH@376 apply; BRANCH+SHAPE@377-378 via ut3_boundary_vector: array boundary goes through ut3_end_slots (ut3_masking.py:120-126: raise if real lengths differ over C; `k=int(...)`; `arange(k)`), length check :150; ARITH@382-384 one-slot masks | F(MASKS): closed end has one real slot | REWRITE-EASY | 'ones'/'open' are pure ARITH; k can be read from the boundary array's shape and the checks dropped |
| ufv_segment (ufvo:388) | 4 | ARITH@436 static slice (start/stop are arguments) | SAME (sliced) | TRACEABLE | |
| ufv_concatenate (ufvo:448) | 4 per piece | ARITH@489-490 pad; BRANCH@493 `np.array_equal` seam check; HOSTLIB@495-496 `.tolist()` in message; ARITH@499-500 concat | F(MASKS): concat | REWRITE-EASY | validity check |
| ufv_save (ufvo:504) | 4 | HOSTLIB@514 np.savez | NO | HOST-ONLY | host I/O by nature |
| ufv_load (ufvo:517) | from file | HOSTLIB@526; `np.asarray(bool)`@529 | SAME (from file) | HOST-ONLY | host I/O |
| ufv_frame_orthogonality_residual (ufvo:534) | 4 | ARITH@561 apply; ARITH@567-573 eye*mask | NO | TRACEABLE | |
| _zero_the_padding (ufvo:578) | via apply fn | ARITH@586-587 apply to ones, `where` | NO | TRACEABLE | |
| _masked_frame_as_ragged (ufvo:590) | 4 | ARITH@621 | NO | TRACEABLE | cores at padded widths |
| ufv_centers_consistency_residual (ufvo:625) | 4 | ARITH@684-689 | NO | TRACEABLE | delegate fv_centers_consistency_residual takes no masks |
| ufv_point_cores (ufvo:692) | down, left, right | ARITH@760 via _point_tt_mask | F(MASKS): left bonds + last right bond | TRACEABLE | r@754 from shapes |
| _point_tt_mask (ufvo:763) | left, right | ARITH@771-772 `np.pad`, concat | F(MASKS) | TRACEABLE | |
| ufv_zero_point_frame (ufvo:796) | 4 | SHAPE@871 ut3frame_to_t3frame (argwhere), then Haar draws at the real sizes; repack@872 | SAME (template's)@874 | REWRITE-HARD | values drawn depend on the real ranks |
| _real_rcond (ufvo:877) | rows, cols | ARITH@885-886 sum, max | NO | TRACEABLE | |
| _real_values (ufvo:889) | rows, cols | ARITH@896-897 arange<count | F(MASKS): prefix over spectrum | TRACEABLE | |
| ufv_lift_factors (ufvo:900) | 4 | ARITH@992-994 apply; @1007-1010 counts, clip, re-mask; @1013 mask*eye; @1020-1024 | NO | TRACEABLE | branches@987 (damping), @1015 (d==1) not mask; linalg.damped_pseudo_inverse takes array rcond, `where` only |
| _real_group_levels (ufvo:1031) | down, up | ARITH@1050-1053 | F(MASKS): prefix over group spectrum | TRACEABLE | |
| ufv_tied_lift_factors (ufvo:1056) | 4 | ARITH@1139-1145 | NO | TRACEABLE | |

## utv_operations.py

| function | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| utv_unstack_frame_stack / utv_stack_frame_stack (utvo:145, 182) | 4 | ARITH@177, 214 via ufv unstack/stack | SAME | TRACEABLE | match_types@218 (G2) |
| utv_to_ut3 (utvo:257) | 4 | ARITH@330 over K; (shared only) BRANCH@337 group check; ARITH@341-348,360-367 pad/broadcast/stack masks; ARITH@379 `_select_real_slots`; ARITH@434-437 concat; ARITH@440 | F(MASKS): tucker [down,up], tt [right,left] (gappy) | REWRITE-EASY | drop group check; `_supercore_real_slots` uses np.ones/np.asarray (common.py:938-939) |
| utv_retract (utvo:445) | down, left, right | ARITH@517-523 rank sums; SHAPE@527 via ut3svd (ut3_svd.py: BRANCH `_real_slots_first`@123, require_concrete_masks@695, `n2=int(max(raw_tucker))`, `r2`@163-164, slices@165-168); re-pad@534 | F(MASKS): truncation masks from ut3svd, repadded | REWRITE-HARD | the slicing is undone by ut3_pad_ranks, but lives in ut3svd |
| utv_corewise_inner (utvo:560) | 4 coordinate | ARITH@596 real indicator, `where` | NO | TRACEABLE | |
| _utv_corewise_norm (utvo:603) | 4 | ARITH@619-621 indicator, moveaxis; corewise `where` (corewise.py:495-500) | NO | TRACEABLE | |
| _coordinate_masks_at (utvo:675) | 4 | ARITH@702 | F(MASKS) | TRACEABLE | |
| utv_orthogonal_gauge_projection, _orthogonal_gauge_projection (utvo:624, 706) | 4 | ARITH@739-741 apply; @754 tied post-pass (ARITH) | NO | TRACEABLE | |
| utv_oblique_gauge_projection (utvo:782) | 4 | ARITH@825-827 apply | NO | TRACEABLE | scan body takes no masks |
| utv_gauge_residual (utvo:849) | 4 | ARITH@891-893, 901 | NO | TRACEABLE | |
| utv_project_ut3_onto_tangent_space (utvo:912) | frame 4, x's 2 | ARITH@975-976; BRANCH@994 via ut3_zipper_boundary('open') (ut3_linalg.py:391-394 `np.any(kx!=ky)` raise, `.tolist()`); ARITH :395-397 | NO | REWRITE-EASY | validity check |
| utv_corewise_lift (utvo:1065) | 4 | ARITH@1146, 1156-1157 | NO | TRACEABLE | group check@1031 is on padded widths |
| _point_masks_at (utvo:1160) | down, left, right | ARITH@1183-1185 | F(MASKS) | TRACEABLE | |
| utv_corewise_lift_transpose (utvo:1188) | 4 | ARITH@1228, 1239 | NO | TRACEABLE | |
| utv_squash_tails (utvo:1242) | 4 | BRANCH/SHAPE@1297 as ufv_squash_tails; ARITH@1298; same boundary helper@1303 | F(MASKS) | REWRITE-EASY | |
| utv_segment (utvo:1311) | 4 (via ufv_segment) | ARITH@1363 | SAME (sliced) | TRACEABLE | |
| utv_concatenate (utvo:1368) | 4 per piece | BRANCH@1400 via ufv_concatenate | F(MASKS) | REWRITE-EASY | |

(utv_unstack/stack_tangent_stack, utv_sum_tangent_stack: coordinates only, no masks. sum_stack does not touch masks.)

## uniform_augmented_frames.py

| function | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| _pad_mask (uaf:76) | 1 | ARITH@81 append False | F(MASKS) | TRACEABLE | |
| _store_seeds (uaf:84) | rows_a, rows_b, pins, count | ARITH@104-105; SHAPE@107-111 host loop: `k=int(count)`, `np.flatnonzero`, random block of size (r.size, k); stream keyed by old count | F(MASKS): `real` | REWRITE-HARD | random draw shape and key depend on ranks |
| _store_completion (uaf:115) | pinned, count, real | ARITH@130-131 prefix_mask(count,width); BRANCH/guard via pad_safe_pinned_completion (linalg.py:1082 require_concrete, 1090 `np.any` raise; 1101-1110 np permutations, ARITH) | NO | REWRITE-EASY | width==0 test@128 is shape |
| ufv_empty_frame (uaf:134) | none | ARITH@176-180 zero ranks, boundary 1 | F(static): widths 0 (modes), 1 (bonds) | TRACEABLE | |
| ufv_augmented_frame (uaf:185) | old 4 | ARITH@239-244; BRANCH@245-248 layout check, `.tolist()`; BRANCH@255-258 target>=old; ARITH@266-270; SHAPE@261 `Ka=int(max(kD,kU))`, `Kb` = OUTPUT PADDED WIDTHS; BRANCH@275 group check; SHAPE@282-287 per-group host loop, `int(kD)`, sized random seeds; ARITH@289-292; SHAPE@296-310 via _store_seeds | F(MASKS): [old mask padded | prefix(k)] | REWRITE-HARD | |
| ufv_augmented_centers (uaf:315) | old_masks, frame 4 | ARITH@381; BRANCH@382-385 containment check; ARITH@386-398 argsort permutations, take_along_axis | NO | REWRITE-EASY | drop check; handles gappy masks |
| _pad_safe_basis (uaf:425) | rows, pins | ARITH@439-441 | NO | TRACEABLE | |
| _u_edge, _u_edge_d (uaf:445, 474) | pins, rows, sel | ARITH; `sel.shape[-1]==0`@462/488 is shape | NO | TRACEABLE | |
| _u_left_edge, _u_right_edge (uaf:549, 614) | rows, pins, sel | ARITH pass to _u_edge | NO | TRACEABLE | scan bodies |
| _selection (uaf:695) | pins count, k_mask | ARITH@702-703 `arange == pins+arange` | F(MASKS) | TRACEABLE | K1 from shape |
| _end_core (uaf:706) | 3 leg masks, empty flag | ARITH@720-722 cumsum one-hot, `where` | NO | TRACEABLE | |
| _utv_align_kernel (uaf:725) | masks, rows, pins, sels, ends (static leaves) | ARITH@756-819 | NO | TRACEABLE | today they arrive as static skeleton leaves |
| utv_align_augmented_frame (uaf:824) | frame 4 | ARITH@885, 901-904; BRANCH@906-909 layout checks; BRANCH@920-925 containment/transport checks; BRANCH@929-933 group check; SHAPE@935-937 `Ka1, Kb1=int(max(out-old))` = OUTPUT WIDTHS; ARITH@938-957; KEY@958-959 partition_static (bool arrays static, common.py:799) | F(MASKS): [old block | prefix(out-old)] | REWRITE-HARD | the kernel is not jitted here |
| ufv_compact_frame (uaf:971) | 4 | ARITH@1012, 1014; BRANCH@1016-1017 fits-level check `int(count.max())`; ARITH@1022-1029 argsort real-first; BRANCH@1030 via make_frame_masks | F(MASKS): prefix at level_widths | REWRITE-EASY | output widths are the argument, not ranks |
| _ufv_aligned_loop_kernel (uaf:1163) | old masks (static in skeleton) | SHAPE@1189 via ufv_augmented_frame; ARITH@1191-1207 | F(MASKS) internally; returns supercores | REWRITE-HARD | jitted; old masks and `schedule` (working, target ranks) are compile keys (uaf:1312) |
| ufv_aligned_augmented_frame (uaf:1210) | old 4 | ARITH@1284 sums; BRANCH@1290-1295 target checks; BRANCH@1300 `all(array_equal(target,old))` skips alignment; SHAPE@1298 via ufv_augmented_frame; KEY@1310-1312 jit; ARITH@1315 level masks from target ranks | F(ranks): prefix at level_widths | REWRITE-HARD | `out[4][:int(out[5])]`@1316 is data, not mask |

## experimental/weights_backend.py (uniform parts)

| function | mask inputs | uses | returns masks? | verdict | notes |
|---|---|---|---|---|---|
| ut3_absorb_weights (:420) | x's and weights' | BRANCH via match_types@481 (equality, G2) | SAME (x's) | REWRITE-EASY | the mask-equality refusal is documented behaviour and lives only in the matcher |
| _ut3_map_real_weights, ut3_reciprocal_weights, ut3_sqrt_weights (:499,546,585) | 2 | ARITH@538-539 `where` | SAME | TRACEABLE | |
| ut3_concatenate_weights (:615) | 2+2 | ARITH@670 `np.concatenate` | F(MASKS): gappy | TRACEABLE | |
| ut3_kronecker_weights (:674) | 2+2 | ARITH@748 outer, reshape | F(MASKS): gappy | TRACEABLE | |
| ut3_weighted_norm, ut3_weighted_inner (:752,798) | via absorb | BRANCH@794/855 | NO | REWRITE-EASY | then ut3_linalg.ut3_norm/inner: NOT CHECKED |
| t3weights_to_ut3weights (:865) | none | ranks from shapes@906-911; prefix_mask@924 | F(shapes) | TRACEABLE | |
| ut3weights_to_t3weights (:928) | 2 | SHAPE@961-962 boolean indexing | NO | HOST-ONLY | |
| ufv_absorb_weights (:983) | masks, weights' | BRANCH via match_types@1033 (G2) | NO | REWRITE-EASY | body never reads masks |
| ufv_weights_from_ut3_weights (:1044) | 2 | ARITH@1086 repeat and slice | F(MASKS) | TRACEABLE | |
| _ufv_map_real_weights, ufv_reciprocal_weights, ufv_sqrt_weights (:1090,1137,1176) | 4 | ARITH@1131-1132 | SAME | TRACEABLE | |
| ufv_concatenate_weights (:1213) | 4+4 | ARITH@1266 | F(MASKS): gappy | TRACEABLE | |
| ufv_kronecker_weights (:1270) | 4+4 | ARITH@1330 | F(MASKS): gappy | TRACEABLE | |
| ufv_weighted_norm, ufv_weighted_inner (:1334,1390) | masks | BRANCH@1385/1427 via absorb; ARITH via utv_corewise_inner | NO | REWRITE-EASY | |
| t3frameweights_to_ut3frameweights (:1432) | none | ranks from shapes; prefix_mask@1480 | F(shapes) | TRACEABLE | |
| ut3frameweights_to_t3frameweights (:1485) | 4 | SHAPE@1518 boolean indexing | NO | HOST-ONLY | |
| ut3_tucker_weights_sharing_residual, ut3_tucker_weights_shared (:1625,1653) | tucker | BRANCH@1646 group check; ARITH@1649 | NO | REWRITE-EASY | |

No function read returns masks that depend on numerical array values (no F(DATA)). ut3svd's new masks come from
`compute_raw_sweep_ranks` of mask sums and caps (ut3_svd.py:149-168), not from singular values.

## 1. Totals per verdict

Counted as table rows (a few rows group sibling functions):

| verdict | rows |
|---|---|
| TRACEABLE | 57 |
| REWRITE-EASY | 23 |
| REWRITE-HARD | 7 |
| HOST-ONLY | 7 |

All 94 are subject to G1-G3 above.

## 2. Hard cases

**ufv_zero_point_frame (ufvo:796), REWRITE-HARD.** Unpacks the template frame to ragged by its real blocks
(`ut3frame_to_t3frame`, argwhere) and has `fv_zero_point_frame` draw a canonical frame at those real sizes, then repacks
to the template's padded sizes. Which random numbers land where depends on the ranks, and the docstring promises equality
with the ragged construction. Reached by backend/optimization/geometry.py:1737 (the optimizers' zero reference frame).

**utv_retract (utvo:445), REWRITE-HARD.** Ranks (mask sums, utvo:517-519) are passed as maxima to `ut3svd`, which slices
its output to `max(1, int(max(raw ranks)))` (ut3_svd.py:163-168) and reorders gappy slots behind an early return
(ut3_svd.py:123). `utv_retract` then pads back to the frame's widths (utvo:534-535), so a fixed-shape route looks
available, but it needs a change in ut3svd; also the output TT width is `max(left width, new r2)`, a value-dependent
width if the right leg exceeds the left padding. Reached by `MANIFOLD.retract` (manifold.py:530), the shared manifold
(manifold.py:1023) and the optimizers (geometry.py:1536-1538).

**_store_seeds (uaf:84), REWRITE-HARD.** A host loop over cores and stack elements draws, for each, a random block of
shape (number of real rows, completion count), from a stream keyed by (seed, store, core) and offset by the old count
(uaf:107-111; augmented_frames.py:172-182). The draw's shape, so its values, depends on the ranks.

**ufv_augmented_frame (uaf:185), REWRITE-HARD.** The output padded widths are `Na + max(kD,kU)` and `Rb + max(kL,kR)`
(uaf:260-262), where the k's are target ranks minus old mask sums; the Tucker completion is seeded by a host loop with
sized draws (uaf:282-287). Reached by `UT3BasePoint.augmented` (uniform_tangent_vectors.py:1310) and by both aligned
paths below.

**utv_align_augmented_frame (uaf:824), REWRITE-HARD.** Output widths are `Na + max(out - old)` and `Rb + max(...)`
(uaf:935-937), with old and out counted from the masks (or out from the given ranks). About six value checks precede
them. Reached by `UT3Tangent.align_augmented` (uniform_tangent_vectors.py:2264) and by `_aligning_pass` (uaf:1056).

**_ufv_aligned_loop_kernel (uaf:1163) and ufv_aligned_augmented_frame (uaf:1210), REWRITE-HARD.** The kernel is already
jitted; the old frame's masks travel as static skeleton leaves (hashed by bytes, common.py:725-728, 783-788) and the
working and target ranks as a static argument (uaf:1307-1312), so a change of either old or target ranks is a new compile
key today. Inside, `ufv_augmented_frame` needs those concrete. The outer function also skips the alignment when target
equals old (uaf:1300). The output is compacted to `level_widths`, which is static. Reached by the frontend
`ufv_aligned_augmented_frame` (uniform_tangent_vectors.py:2691) and fitting.py:1994 (`augmented_start`, rank
continuation).

**HOST-ONLY.** ut3frame_to_t3frame (`UT3Frame.to_t3frame`, uniform_tangent_vectors.py:432; also inside the zero point
frame), ut3coordinates_to_t3coordinates (uniform_tangent_vectors.py:1405), ut3tangent_to_t3tangent, and
ut3weights_to_t3weights / ut3frameweights_to_t3frameweights (experimental/weights.py:679, 1230) produce ragged arrays
whose shapes are the ranks. ufv_save / ufv_load (uniform_tangent_vectors.py:571-577, 1029-1034, 1662-1672;
corewise_vectors.py:675, 684) are file I/O.

## 3. Widths

| width notion | source | where |
|---|---|---|
| frame's nD, nU, rL, rR, N | array shapes | ufvo:103-106 (`ufv_coordinate_shapes`); ufvm:169-173, 223-227 |
| `frame_padded_width` | array shape; it is the padded MODE size N (`frame[0].shape[-1]`), not a rank width | sampling/sampling_variables.py:2633-2662 |
| `ufv_frame_widths(N,n,r)` = (min(n,N), min(n,N,r*r), r, r) | three ints | ufvm:73-94; in fitting n, r = max of the TARGET ranks, so the level widths follow the target ranks (fitting.py:1993) |
| point TT width r = max(rL,rR) | shapes | ufvo:754; ufvo:1012; utvo:1153 |
| join / concatenate widths | max of shapes | ufvo:482-483; utvo:1407 |
| converters' default widths | max of ragged core shapes, at least 1; rL also covers rR[d] | ufvc:308-312, 414-418 |
| utv_to_ut3 widths nD+nU, rR+rL | shapes | utvo:339 (shared), 391-442 |
| empty frame | 0 (Tucker), 1 (bonds) | uaf:179-181 |
| augmented frame nT = Na+Ka, rT = Rb+Kb | Na, Rb from shapes (uaf:260); Ka, Kb from RANKS (uaf:261) | returns `split=(Na,Rb)` |
| aligned pass nT1 = Na+Ka1, rT1 = Rb+Kb1 | Na, Rb = the `split` argument; Ka1, Kb1 from RANKS | uaf:935-937 |
| compacted frame | the `level_widths` argument (static ints); counts only checked against them | uaf:1013-1021 |
| ut3svd output n2, r2 | max of RANKS | ut3_svd.py:163-164 |
| utv_retract output | frame nD; max(frame rL, r2) | utvo:534-535 |

So the places where an output's padded size depends on ranks: ufv_augmented_frame, utv_align_augmented_frame, ut3svd
(used by utv_retract). Compaction changes the padded size, but to the caller's static widths.
`geometry.py:1287` builds a geometry's coordinate masks by running `ut3_orthogonal_representations` on zeros, on host.

## 4. Rank increase

| operation | inputs | new masks | padded size |
|---|---|---|---|
| ufv_empty_frame (uaf:134) | shape, N, C | from zero ranks, boundary 1 | widths 0 / 1 |
| ufv_augmented_frame (uaf:185) | old orthogonal frame (masks must count an orthogonal representation), target tucker_ranks / tt_ranks, sharing, seed | mD=[old mD padded to Na, prefix(kD,Ka)], same for mU, mL, mR with k = target store ranks - old counts (uaf:253-270). Generally GAPPY | grows: (Na+Ka, Rb+Kb), from ranks. Data: old block kept, completion columns orthonormal to it (pinned QR/SVD) |
| ufv_augmented_centers (uaf:315) | old centers, old coordinate masks, new frame | none returned; old real slots are moved, via argsort, to the new masks' first real slots | to the frame's widths |
| utv_align_augmented_frame (uaf:824) | augmented frame, tangent coordinates, split, optional output ranks | [old block masks (first Na / Rb) , prefix(out-old)] (uaf:939-940) | (Na+max, Rb+max): shrinks from the augmented widths to the output's when truncating |
| ufv_compact_frame (uaf:971) | frame, level_widths | prefix masks of the counts (uaf:1030) | exactly level_widths |
| ufv_aligned_augmented_frame (uaf:1210) | old frame, target ranks (no stack), hint, level_widths | prefix masks of the target store ranks at level_widths (uaf:1315) | level_widths |
| driver: fitting.py:1974-1996 (`augmented_start`) | x_old, target ranks | reads old ranks as mask sums (:1980), branches on zero ranks (:1983), empty or orthogonalized old frame | level_widths = ufv_frame_widths(N, max n, max r) |
| ut3_pad_ranks (ut3_operations.py:250-297) | T3 .data, n, r | append False | to (n, r), arguments |

## 5. Prefix assumption

Assumes or enforces prefix:
- `ufv_make_frame_masks` / `prefix_mask`: all masks it makes are prefixes (ufvm:130-133). Its users: orthogonal representations, converters, compaction, aligned level masks.
- `ut3_orthogonal_representations`: output is prefix except the two boundary rows (input's masks, ufvc:147-148); with `already_left_orthogonal=True` it first moves real slots first (ufvc:129-130, ut3_masking.py:192), since the next sweep reads prefixes.
- `t3_orthogonal_representations` uniform path: interior bond masks are rebuilt as `prefix_mask(rank)` (fvc:241-243), relying on the SVD to sort content into leading slots.
- `ufv_zero_point_frame` declares `limitations='prefix masks'` (ufvo:814): it repacks real blocks into leading slots but returns the template's masks.
- Properties "prefix masks" on returns of the converters, `ufv_squash_tails`, `ufv_segment`, augmented centers etc. are conditional ("if data"); checked from mask values by the matcher when asked for as an argument property (type_patterns.py:1164-1171).
- `_real_values`, `_real_group_levels` (ufvo:889, 1031) use prefix over a SPECTRUM, not over a mask axis.
- fitting.py:1874 applies `_real_slots_first` to x (context not read).

Produces gappy masks:
- `ufv_augmented_frame`, `utv_align_augmented_frame` (old block padded, then new block) (uaf:266-270, 939-940).
- `utv_to_ut3`: [D | V] Tucker mask, [R | L] TT mask (utvo:434-437).
- ut3/ufv concatenate and kronecker weights (weights_backend.py:670, 748, 1266, 1330).
- `ufv_coordinates_sum_stack`: OR over the stack (ufvo:255) (union of prefixes is a prefix; a union of gappy need not be).
- `ufv_concatenate`, `ufv_segment`, stack/unstack, reverse: preserve whatever comes in.

Gap-tolerant by construction (read the mask, assume nothing): ufv apply functions, augmented centers (argsort), compaction
(argsort), `_end_core` (first real slot by cumsum, uaf:720), `_store_seeds` (flatnonzero), pad_safe_svd /
pinned completion (argsort), ut3_end_slots, ut3_zipper_boundary, the argwhere converters. Note
`t3frame_to_ut3frame` always packs into leading slots. A closed boundary leg has one real slot, slot 0 (ufvo:382).

## 6. Sharing

- Group Tucker rank masks must be equal slot by slot; checked on host by `_validate_group_tucker_rank_masks`
  (sh:954-964, `np.array_equal`, raises). Callers: ut3_tie_tucker_factors (sh:451), ut3_sharing_residual (sh:1010),
  ufv_shared_frame_data (sh:1098), ufv_share_tucker_coordinates_corewise (sh:1165), utv_to_ut3 when shared (utvo:337),
  ut3svd (ut3_svd.py:122, 229), weights residual (weights_backend.py:1646).
- NOT checked in ufv_share_tucker_coordinates / ufv_tied_coordinates_residual / ufv_tied_lift_factors (they take the
  companion built by ufv_shared_frame_data, which checked). `_real_group_levels` reads the group's first mode's down
  mask and sums the members' up masks (ufvo:1049-1051).
- uniform_augmented_frames compares old down masks and counts across a group (uaf:274-277, 927-933) and builds group
  index tables on host from `sharing` (not from masks).
- Groups themselves come from the `sharing` labels, static, not from masks. `SharedFrameData` holds no masks; its pytree
  aux is (groups, row_splits, layout) (sh:1216-1220), row_splits from padded widths.

## 7. Surprises

1. The signature matcher is itself a value-reader of masks on every call (G1-G3): equality of like-named masks, rank
   sizes, cache keys on mask bytes. Some documented refusals (weights' masks equal the object's) exist only there.
2. In most of the backend the work needed is mechanical: the mask algebra is already fixed-shape. The value-dependent
   cores are few: augmentation/alignment (rank increase), retraction's ut3svd, the zero point frame, ragged converters,
   and validity checks.
3. The rank-increase path is jitted already and recompiles for new old ranks AND new target ranks (static schedule),
   besides any change of widths.
4. `ufv_augmented_frame`'s output widths depend on ranks even when the final level widths are fixed; only the
   compaction at the end restores a static size.
5. `get_backend` inference uses data arrays only, so with traced masks and numpy data the `np.` calls on masks would fail
   (masks would have to join the inference). In-place assignment on a mask: ufvc:147-148.
6. `_supercore_real_slots` (common.py:929-939), used by utv_to_ut3, utv_corewise_inner and the norm, builds indicators
   with `np.ones` / `np.asarray`, a host route that hides inside an otherwise arithmetic function.
7. Mask-keyed static objects outside this census's files (ValueHashedMasks common.py ~685-699, geometry's
   `readonly_mask_copies`, geometry.py:1290) make masks part of compile keys for the optimizers: not checked here.

## Not checked

ut3_linalg.ut3_norm / ut3_inner; ut3_svd beyond the lines cited; ut3_orthogonalization sweeps beyond the two
supercore functions and `_tt_left_sweep_pad_masks`; tt_orthogonalization's pad-safe step bodies (they take mask arrays
and call pad_safe_svd); ranks.compute_raw_sweep_ranks; the frontend `padded` / resize methods; sampling; optimization.
`ranks.compute_orthogonal_representation_ranks` is fixed-shape np arithmetic (ranks.py:783-802).
`ranks.oversampled_ranks` / `compute_minimal_ranks` take target ranks (not masks) and run on host.
