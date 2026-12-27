# Census A: uniform frontend methods and their dependence on the masks

Branch graded-messages at a101b5064. Read-only; nothing was run except one tiny `signature_statements` import to list
the safety checks. "Verified by reading" means the frontend line and one backend level; the zero-padding
equivalences behind JOINT-IF-JUNK are arguments from the code, not tested.

Files: U = t3toolbox/uniform_tucker_tensor_train.py, V = t3toolbox/uniform_tangent_vectors.py,
C = t3toolbox/corewise_vectors.py, W = t3toolbox/experimental/weights.py. Backend files are under
t3toolbox/backend/{algebra,sampling,base}/ and t3toolbox/experimental/weights_backend.py. Line numbers in the
`line` column are in the class's own file.

Conventions: `shape` counts as static structure (a method reading only `shape` is MASKS). Array shapes are not
values (a method reading only array shapes is DATA). `validate`-type methods are listed as SPLIT (they compare
mask shapes with array shapes, read no values). A row naming several methods counts once per name.

## Note S (every sampling method)

Path: `ut3_sampling` / `utv_sampling` -> `sampling_variables.sampling_variables` (the engine). Class by argument:
- default boundaries 'ones': **JOINT-IF-JUNK**. Masks zero every input (sampling_variables.py:3520-3528, `_masked` 2392),
  give "ones on the real slots" of the end bonds (`_boundary_vector` 1712-1714), mask the sweep starts and end steps
  (2005-2007, 2020-2022) and re-mask outputs (3562-3567; utv transposes again, utv_sampling.py:259-260).
  Reliance on output re-masking: with zero-padded inputs and mask-ones ends a gradient is zero on pad slots; with plain
  ones at the ends it would not be (argued, not tested).
- a boundary vector: **JOINT** (scattered into the end mask's real slots, 1715-1717; its length is checked against the
  mask count).
- an 'open' leg: **HOST** (output leg size = mask count, `_leg_sizes` 1662-1677, `_real_slots` 1859-1873).
The class column gives HOST (the strongest). Also: `require_concrete_masks` refuses traced masks (3396); the masks are
part of the compiled-program key (`readonly_mask_copies`, 3483) under `lru_cache(maxsize=512)` (2208).
`probe` and `probe_*_transpose` refuse an open right leg on the frontend, an open left leg is allowed.

## Note F (the same-frame guard)

`_require_equal_frames` (V:809-815): skipped if both are the same object; otherwise
`safety.frames_equal_or_skip` on `ufv_apply_frame_masks(a.data)` and `..(b.data)`, i.e. the FOUR MASKED SUPERCORES ONLY.
Neither masks nor `shape` are compared. Skipped under unsafe mode and under a jax trace (safety.py:295-314).

## Tables

### UT3Masks

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| __post_init__ | 424 | - | MASKS | NONE | - | read-only host copies (426-430) |
| data | 433 | - | MASKS | NONE | - | returns (tucker_edge_mask, tt_edge_mask) |
| __hash__/__eq__ (inherited) | common.py:691,694 | ValueHashedMasks._content_key (common.py:684) | MASKS | NONE | - | shape+dtype+bytes of each mask |

### UniformTuckerTensorTrain

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| supercores | 461 | - | DATA | NONE | - |  |
| data | 469 | - | SPLIT | NONE | - | bundles arrays, shape, masks.data |
| d | 491 | - | DATA | NONE | - | array shape |
| n | 496 | - | DATA | NONE | - | array shape |
| N | 501 | - | DATA | NONE | - | array shape |
| r | 506 | - | DATA | NONE | - | array shape |
| stack_shape | 511 | - | DATA | NONE | - | array shape |
| uniform_structure | 516 | - | DATA | NONE | - | array shapes only |
| tucker_ranks | 524 | mask.sum | MASKS | NONE | - | host int array |
| tt_ranks | 529 | mask.sum | MASKS | NONE | - | host int array |
| structure | 534 | - | MASKS | NONE | - | shape + ranks + stack |
| size | 544 | - | MASKS | NONE | - | prod(shape) |
| data_size | 549 | - | MASKS | NONE | - | from ranks and shape (563-565) |
| validate | 568 | match_types | SPLIT | NONE | shapes only: mask shapes against core shapes | reads no mask values |
| __post_init__ | 574 | validate | SPLIT | NONE | as validate | shape cast to Python ints |
| __repr__ | 578 | - | MASKS | NONE | - | shape and array shapes, no values |
| apply_masks | 584 | ut3_masking.ut3_apply_masks | JOINT-IF-JUNK | SAME | - | the operation IS zeroing the padding: identity on zero-padded input (ut3_masking.py:66-106) |
| to_dense | 594 | ut3_conversions.ut3_to_dense | HOST | NONE | end_slots raises if a closing-vector/open leg has unequal real lengths over C (ut3_masking.py:120-123); boundary length check | HOST for 'open' (leg length = mask count, ut3_conversions.py:143-148); JOINT for a vector (scatter into end-mask slots, 135-136); default 'ones' = JOINT-IF-JUNK (mask used as ones, slicing by shape) |
| from_t3 | 625 | ut3_conversions.t3_to_ut3 | SPLIT | F(MASKS) | require_pads_cover | ragged input: arrays zero-padded, masks = prefix from core shapes (ut3_conversions.py:67-88) |
| to_t3 | 651 | ut3_conversions.ut3_to_t3 | HOST | NONE | - | boolean indexing by masks (ut3_conversions.py:256-282) |
| reverse | 665 | ut3_operations.ut3_reverse | SPLIT | F(MASKS) | - | both reversed (ut3_operations.py:440-441) |
| segment | 679 | ut3_operations.ut3_segment | SPLIT | F(MASKS) | >= 1 site | slices (342-343) |
| concatenate | 715 | ut3_operations.ut3_concatenate | SPLIT | F(MASKS) | seam end masks must be equal slot by slot, ValueError (ut3_operations.py:397-401); equal stacks | arrays padded and concatenated without mask values (389-407); the check compares mask VALUES |
| squash_tails | 738 | ut3_operations.ut3_squash_tails | JOINT | F(MASKS) | as to_dense for a vector | vector: scattered by end mask (ut3_operations.py:110-111); 'ones' = JOINT-IF-JUNK; new end mask = [True,False..] unless 'open' (114-117); array shape unchanged |
| unscale_modes | 775 | data_preparation.ut3_unscale_modes | JOINT-IF-JUNK | SAME | packed mode sizes and width vs self (static) | masks only select real slots and scales (data_preparation.py:991-1000); they also decide which entries set the result dtype |
| __mul__ | 828 | ut3_linalg.ut3_scale | DATA | SAME | type/shape of scalar | last TT core scaled; masks passed through (ut3_linalg.py:128) |
| __truediv__ | 865 | via __mul__ | DATA | SAME | shape of s |  |
| allclose | 880 | squash_tails, __sub__, norm | JOINT | NONE | comparison_rtol; no explicit mask equality | squash (ones), then ut3_even_out + ut3_add (shares legs by mask) + pad-safe norm (907-914) |
| corewise_equal | 916 | cw.corewise_equal, common._supercore_real_slots(ut3_apply_masks) | JOINT | NONE | compares mask VALUES and shape, returns False on mismatch (924-927) | eager Python bool |
| __neg__ | 929 | via __mul__ | DATA | SAME | - |  |
| __add__ | 937 | ut3_linalg.ut3_add | JOINT | F(MASKS) | leg real sizes must agree per stack element, ValueError (ut3_linalg.py:196-199) | direct sum is SPLIT, then _share_boundary_legs builds matrices from end-mask VALUES and applies them to end cores (ut3_linalg.py:174-214); F(MASKS): concatenation, end rows overwritten with x's mask |
| direct_sum | 963 | ut3_linalg.ut3_direct_sum | SPLIT | F(MASKS) | match_types | arrays block-stacked (269-279), masks concatenated (280-281); no mask values in arrays |
| __sub__ | 987 | ut3_linalg.ut3_even_out x2, then __add__(-y) | JOINT | F(MASKS) | as __add__ | ut3_even_out itself is JOINT-IF-JUNK (ut3_linalg.py:78-85) |
| sum_stack | 1011 | ut3_linalg.ut3_sum_stack | JOINT | F(MASKS) | leg sizes must agree across summed elements (via _share_boundary_legs) | block diagonal then share legs (337-344); axis=() returns x |
| inner | 1039 | ut3_linalg.ut3_inner | JOINT | NONE | open legs: real lengths equal per stack element, ValueError (ut3_linalg.py:391-394); matrix boundary must have real lengths (401-403) | default: squash ('ones') + pad-safe left orthogonalization using rank arithmetic (762-768); 'open' pairs k-th real slots (395-397); matrix boundaries scattered by masks (699-714). use_orthogonalization=False with closed legs = JOINT-IF-JUNK; the scalar mathematically needs only zero padding in that default-leg case. Under jax: custom_jvp closes over shape+masks (766-767, 627-654) |
| norm | 1085 | ut3_linalg.ut3_norm | JOINT | NONE | as squash_tails | same remarks as inner (ut3_linalg.py:685-693; _norm_jax 602-624) |
| entries | 1118 | ut3_sampling.ut3_entries -> sampling engine | HOST | NONE | require_concrete_masks; boundary length check (sampling_variables) | see note S below |
| apply | 1183 | ut3_sampling.ut3_apply | HOST | NONE | as entries; ww mode_sizes/N vs self (static) | note S |
| probe | 1245 | ut3_sampling.ut3_probe | HOST | NONE | as apply; open right leg refused (1315) | note S; returns PackedVectors(.., self.shape) |
| apply_corewise_transpose | 1321 | ut3_sampling.ut3_apply_corewise_transpose; _cotangent | HOST | SAME | as apply | note S; output re-masked with point's masks |
| entries_corewise_transpose | 1399 | ut3_sampling.ut3_entries_corewise_transpose | HOST | SAME | as entries | note S |
| probe_corewise_transpose | 1436 | ut3_sampling.ut3_probe_corewise_transpose | HOST | SAME | as probe | note S |
| pushforward | 1504 | ut3_operations.ut3_pushforward; t3._core_directions | SPLIT | F(MASKS) | v must have the SAME masks as the point, np.array_equal, ValueError (corewise_vectors.py:933-936) | arrays = jet cores, no mask values (ut3_operations.py:235-242); masks doubled, end rows zero-halved (243-247) |
| probe_corewise_tangent | 1547 | ut3_sampling.ut3_probe_corewise_tangent | HOST | NONE | direction masks == point masks (corewise_vectors.py:934) | note S |
| probe_corewise_hessian | 1605 | ut3_sampling.ut3_probe_corewise_hessian | HOST | SAME | direction masks == point masks | note S |
| apply_corewise_tangent | 1668 | ut3_sampling.ut3_apply_corewise_tangent | HOST | NONE | direction masks == point masks | note S |
| apply_corewise_hessian | 1709 | ut3_sampling.ut3_apply_corewise_hessian | HOST | SAME | direction masks == point masks | note S |
| entries_corewise_tangent | 1762 | ut3_sampling.ut3_entries_corewise_tangent | HOST | NONE | direction masks == point masks | note S |
| entries_corewise_hessian | 1797 | ut3_sampling.ut3_entries_corewise_hessian | HOST | SAME | direction masks == point masks | note S |
| sum | 1843 | ut3_sampling.ut3_full_sum | JOINT-IF-JUNK | NONE | axis must be None | apply with ones, default legs (ut3_sampling.py:196-200); N padding masked from shape |
| down_orthogonalize_tucker_cores | 1860 | ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores | JOINT | F(MASKS) | - | pad-safe SVD with row/col/out masks; new ranks min(n,N) (ut3_orthogonalization.py:218-234); padded shapes static |
| up_orthogonalize_tt_cores | 1874 | ..ut3_up_orthogonalize_tt_cores | JOINT | F(MASKS) | - | rank min(n, rL*rR) (304-319) |
| left_orthogonalize_tt_cores | 1888 | ..ut3_left_orthogonalize_tt_cores | JOINT | F(MASKS) | - | rank recurrence + pad_masks (367-372) |
| right_orthogonalize_tt_cores | 1902 | ..ut3_right_orthogonalize_tt_cores | JOINT | F(MASKS) | - | as left, reversed (408-415) |
| is_left_orthogonal | 1916 | ut3_orthogonalization.ut3_orthogonality_residual | JOINT | NONE | - | compares Gram with eye*mask (ut3_orthogonalization.py:65-78) |
| is_right_orthogonal | 1927 | same | JOINT | NONE | - | same |
| minimal_ranks | 1937 | ranks.compute_minimal_ranks | MASKS | NONE | - | host |
| oversampled_ranks | 1952 | ranks.oversampled_ranks | MASKS | NONE | - | host |
| has_minimal_ranks | 1975 | ranks.has_minimal_ranks | MASKS | NONE | - | host |
| t3svd | 1987 | ut3_svd.ut3svd | HOST | F(MASKS) | check_numerical_properties (2029: 'tied', 'orthogonal(tt[0])' if assume_orthogonal); group Tucker masks equal (sharing.py:959-964) | OUTPUT WIDTHS n2,r2 = max raw rank from mask counts (ut3_svd.py:163-168); gappy masks trigger _real_slots_first (123; ut3_masking.py:192-193); returns singular values too |
| has_shared_tucker_factors | 2035 | sharing.ut3_tucker_factors_shared -> ut3_sharing_residual | JOINT-IF-JUNK | NONE | group masks must be equal, ValueError (sharing.py:1010, 959-964) | residual on masked Tucker supercore (sharing.py:1012-1030) |
| rank_adjustment_sweep | 2067 | ut3_svd.ut3_rank_adjustment_sweep | HOST | F(MASKS) | check_numerical_properties (2116: 'tied'); group masks equal (ut3_svd.py:229) | shapes cut to max new rank (ut3_svd.py:301-305); extra orthogonalization branch if some n_i > N_i by mask count (231-232) |
| unstack | 2120 | ut3_operations.ut3_unstack | SPLIT | F(MASKS) | - | arrays and masks unstacked side by side (ut3_operations.py:465-474); each leaf keeps the padded widths |
| stack | 2129 | ut3_operations.ut3_stack | SPLIT | F(MASKS) | same shape,d,N,n,r (2143-2148; ut3_operations.py:503) |  |
| contains_jax | 2154 | - | DATA | NONE | - |  |
| to_jax | 2157 | common.to_jax | DATA | SAME | - |  |
| to_numpy | 2163 | common.to_numpy | DATA | SAME | - |  |
| copy | 2168 | - | DATA | SAME | - | masks object shared |
| zeros | 2180 | ut3_constructors.ut3_zeros | MASKS | F(MASKS) | rank args | arrays from static args, masked (ut3_constructors.py:96-119) |
| ones | 2207 | ..ut3_ones | MASKS | F(MASKS) | - | ones on real slots: needs masks to build |
| randn | 2228 | ..ut3_corewise_randn | MASKS | F(MASKS) | - | random, masked |
| save | 2275 | ut3_constructors.ut3_save | SPLIT | NONE | - | writes both (ut3_constructors.py:231-236) |
| load | 2301 | ..ut3_load | SPLIT | F(MASKS) | file kind | masks from file (266) |

### UT3FrameMasks

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| __post_init__ | 68 | - | MASKS | NONE | - | read-only host copies (71-74) |
| data | 77 | - | MASKS | NONE | - | (down_mask, up_mask, frame_left_mask, frame_right_mask) |
| __hash__/__eq__ (inherited) | common.py:691,694 | ValueHashedMasks | MASKS | NONE | - |  |

### UT3Frame

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| data | 182 | - | SPLIT | NONE | - | 4 supercores + shape + masks.data |
| d / N / nD / nU / rL / rR | 205-225 | - | DATA | NONE | - | six properties, array shapes |
| stack_shape | 229 | - | DATA | NONE | - |  |
| uniform_structure | 234 | - | DATA | NONE | - |  |
| coordinate_shapes | 240 | - | DATA | NONE | - |  |
| down_ranks / up_ranks / left_ranks / right_ranks | 248-260 | mask.sum | MASKS | NONE | - | four properties |
| structure | 264 | - | MASKS | NONE | - |  |
| size | 279 | - | MASKS | NONE | - | prod(shape) |
| data_size | 284 | - | DATA | NONE | - | padded sizes (unlike UniformTuckerTensorTrain.data_size, which counts real ones) |
| apply_masks | 288 | ufv_masking.ufv_apply_frame_masks | JOINT-IF-JUNK | SAME | - | the operation is zeroing (ufv_masking.py:137-194) |
| orthogonality_residual | 298 | ufv_operations.ufv_frame_orthogonality_residual | JOINT | NONE | - | Gram vs eye*mask (ufv_operations.py:560-575) |
| is_orthogonal | 304 | orthogonality_residual | JOINT | NONE | - |  |
| minimal_ranks | 314 | ranks.compute_minimal_ranks; bvf._tensor_tt_ranks | MASKS | NONE | - |  |
| has_minimal_ranks | 327 | ranks.has_minimal_ranks | MASKS | NONE | - |  |
| has_numerically_minimal_ranks | 344 | is_orthogonal & has_minimal_ranks | JOINT | NONE | - |  |
| tangent_space_dimension | 358 | ranks.compute_manifold_dim | MASKS | NONE | - | Python loop over C (366-379) |
| allclose | 381 | ufv_apply_frame_masks x2; _supercores_allclose | JOINT-IF-JUNK | NONE | match_types; mask VALUES of the two are NOT compared | each masked by its own masks (406-408) |
| from_t3frame | 412 | ufv_conversions.t3frame_to_ut3frame | SPLIT | F(MASKS) | require_pads_cover | prefix masks from ragged core shapes (ufv_conversions.py:302-328) |
| to_t3frame | 429 | ufv_conversions.ut3frame_to_t3frame(apply_masks()) | HOST | NONE | - | np.argwhere on masks (ufv_conversions.py:234-245) |
| reverse | 439 | ufv_operations.ufv_frame_reverse | SPLIT | F(MASKS) | - | left/right masks swap with their cores (ufv_operations.py:300-309) |
| squash_tails | 457 | ufv_operations.ufv_squash_tails | JOINT | F(MASKS) | boundary length/leg-length checks | as T3 squash (ufv_operations.py:375-385) |
| segment | 480 | ..ufv_segment | SPLIT | F(MASKS) | >= 1 site |  |
| concatenate | 503 | ..ufv_concatenate | SPLIT | F(MASKS) | seam left and right masks equal slot by slot, ValueError (ufv_operations.py:491-496); equal C |  |
| random_orthogonal | 524 | UniformTuckerTensorTrain.randn; ut3_orthogonal_representations | MASKS | F(MASKS) | - | constructor from static args |
| random_orthogonal_like | 546 | same, ranks from frame masks | MASKS | F(MASKS) | - | reads down_ranks, tensor TT ranks, shape, stack, contains_jax; no array values (564-566) |
| save | 569 | ufv_operations.ufv_save | SPLIT | NONE | - |  |
| load | 574 | ..ufv_load | SPLIT | F(MASKS) | file kind |  |
| supercores | 581 | - | DATA | NONE | - |  |
| contains_jax | 592 | - | DATA | NONE | - |  |
| to_jax / to_numpy / copy | 596-606 | - | DATA | SAME | - | three methods |
| __repr__ | 608 | - | MASKS | NONE | - | shape + widths |
| validate / __post_init__ | 613,620 | match_types | SPLIT | NONE | shapes only |  |
| unstack | 623 | ufv_operations.ufv_unstack | SPLIT | F(MASKS) | - |  |
| stack | 632 | ufv_operations.ufv_stack | SPLIT | F(MASKS) | shapes |  |
| probe_transpose | 641 | utv_sampling.utv_probe_transpose | HOST | SAME | require_concrete_masks; open right refused | note S; returns UT3Cotangent(self, coords) |
| apply_transpose | 718 | utv_sampling.utv_apply_transpose | HOST | SAME | require_concrete_masks | note S |
| entries_transpose | 765 | utv_sampling.utv_entries_transpose | HOST | SAME | require_concrete_masks | note S |

### UT3BasePoint

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| __post_init__ / validate | 941,946 | match_types | SPLIT | NONE | shapes only (frame masks among them) |  |
| tucker_centers / tt_centers | 951,955 | - | DATA | NONE | - |  |
| d | 959 | frame.d | DATA | NONE | - |  |
| shape | 963 | frame.shape | MASKS | NONE | - |  |
| stack_shape | 967 | - | DATA | NONE | - |  |
| data | 971 | - | SPLIT | NONE | - | (frame.data, centers) |
| to_jax / to_numpy / copy | 995-1003 | - | DATA | SAME | - |  |
| contains_jax | 1008 | - | DATA | NONE | - |  |
| size | 1012 | - | MASKS | NONE | - |  |
| data_size | 1017 | - | DATA | NONE | - |  |
| __repr__ | 1021 | - | MASKS | NONE | - |  |
| save | 1026 | ufv_operations.ufv_save | SPLIT | NONE | - |  |
| load | 1032 | ufv_load | SPLIT | F(MASKS) | file kind |  |
| to_ut3 | 1037 | ufv_operations.ufv_point_cores | SPLIT | F(MASKS) | - | arrays: down, pad(left[:-1]), pad(Hc[-1]) with no mask values (ufv_operations.py:751-760); TT mask = left[:-1] + right[-1] (_point_tt_mask 763-772) |
| as_tangent | 1066 | ufv_operations.ufv_point_coordinates | DATA | SAME | - | zeros_like and concat (790-793) |
| consistency_residual | 1088 | ufv_centers_consistency_residual | JOINT-IF-JUNK | NONE | - | masks only zero padding of centers and frame (ufv_operations.py:683-689, 578-622), then ragged-form residual |
| is_consistent | 1110 | consistency_residual | JOINT-IF-JUNK | NONE | - |  |
| unstack | 1118 | utv_operations.utv_unstack_frame_stack | SPLIT | F(MASKS) | - |  |
| stack | 1126 | utv_stack_frame_stack | SPLIT | F(MASKS) | shapes |  |
| reverse | 1134 | frame.reverse; ufv_coordinates_reverse | SPLIT | F(MASKS) | - |  |
| squash_tails | 1155 | utv_operations.utv_squash_tails | JOINT | F(MASKS) | boundary checks | centers masked and end legs contracted through end masks (utv_operations.py:1295-1308) |
| segment | 1182 | utv_segment | SPLIT | F(MASKS) | sites |  |
| concatenate | 1209 | utv_concatenate | SPLIT | F(MASKS) | frame seam masks equal (ufv_operations.py:491-496) |  |
| allclose | 1220 | UT3Frame.allclose; ufv_apply_coordinates_masks; _supercores_allclose | JOINT-IF-JUNK | NONE | mask values of the two not compared | (1231-1236) |
| from_t3basepoint | 1240 | _packed_frame; t3coordinates_to_ut3coordinates | SPLIT | F(MASKS) | pads cover | widths from ragged frame ranks (1386-1391) |
| to_t3basepoint | 1254 | frame.to_t3frame; _ragged_coordinates | HOST | NONE | - |  |
| augmented | 1262 | _old_base_point_data, _manifold_ranks, ufv_augmented_frame, ufv_augmented_centers | HOST | F(MASKS) | old masks must count an orthogonal representation (uniform_augmented_frames.py:243-248); target boundary ranks 1; containment; equal old down masks within a sharing group (274-277); mixed zero/nonzero old points raise (uniform_tangent_vectors.py:2553-2558); tied check in safe mode (2561-2564) | OUTPUT WIDTHS from max completion count (261-262); zero-rank branch chosen by mask counts |
| at_augmented_frame | 1316 | ufv_augmented_centers | JOINT | SAME (the given frame's) | ValueError if new store has fewer real slots (uniform_augmented_frames.py:382-385) | centers permuted real-first and placed into the new frame's real slots by argsort of masks (386-399) |

### _UniformCoordinatesAtFrame (inherited by UT3Tangent, UT3Cotangent)

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| __post_init__ / validate | 1434,1439 | match_types | SPLIT | NONE | shapes only |  |
| tucker_coordinates / tt_coordinates | 1444,1448 | - | DATA | NONE | - |  |
| d / frame_stack_shape / tangent_stack_shape / stack_shape | 1452,1460-1471 | - | DATA | NONE | - |  |
| shape | 1456 | - | MASKS | NONE | - |  |
| data | 1476 | - | SPLIT | NONE | - |  |
| to_jax / to_numpy / copy | 1512-1520 | - | DATA | SAME | - |  |
| contains_jax | 1525 | - | DATA | NONE | - |  |
| size | 1529 | - | MASKS | NONE | - |  |
| data_size | 1534 | - | DATA | NONE | - |  |
| __repr__ | 1538 | - | MASKS | NONE | - |  |
| __add__ / __sub__ | 1560,1568 | cw.corewise_add/sub | DATA | SAME (left operand's frame) | same frame (note F) | arithmetic needs no masks; only the guard does |
| __mul__ / __truediv__ / __neg__ | 1576-1601 | cw.corewise_scale | DATA | SAME | scalar ndim 0 |  |
| zeros | 1612 | np.zeros | DATA | SAME | - | only the frame's array widths (1619-1624) |
| zeros_like | 1627 | zeros | DATA | SAME | - |  |
| unit | 1636 | ufv_apply_coordinates_masks | MASKS | SAME | ValueError if the index lies in padding at some stack element (1651-1654) |  |
| save | 1659 | ufv_save | SPLIT | NONE | - |  |
| load | 1666 | ufv_load | SPLIT | F(MASKS) | file kind |  |
| reverse | 1675 | ufv_coordinates_reverse; frame.reverse | SPLIT | F(MASKS) | - |  |
| segment | 1696 | utv_segment | SPLIT | F(MASKS) | sites |  |
| concatenate | 1721 | utv_concatenate | SPLIT | F(MASKS) | frame seam masks equal |  |
| sum_tangents | 1732 | utv_sum_tangent_stack | DATA | SAME | axis range |  |
| unstack_tangents | 1753 | utv_unstack_tangent_stack | DATA | SAME | - |  |
| unstack_frame | 1758 | utv_unstack_frame_stack | SPLIT | F(MASKS) | - |  |
| stack_tangents | 1767 | utv_stack_tangent_stack | DATA | SAME (first leaf's frame) | all leaves at the same frame (note F) (1775-1776) |  |
| stack_frame | 1782 | utv_stack_frame_stack | SPLIT | F(MASKS) | equal padded widths, K, shape (1790-1793) |  |

### UT3Tangent

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| to_ut3 | 1860 | utv_operations.utv_to_ut3 | JOINT-IF-JUNK | F(MASKS) | - | block construction; masks only zero padding and pick real entries for a scale (utv_operations.py:378-381, 440-441); output masks = [D,V], [R,L] concatenations (434-437). shared_data is not passed by this method |
| to_dense | 1878 | to_ut3().to_dense | HOST | NONE | as UT3 to_dense | 'open' leg |
| squash_tails | 1898 | utv_squash_tails | JOINT | F(MASKS) | boundary checks |  |
| gauged | 1926 | _gauged | JOINT-IF-JUNK | SAME | check_numerical_properties (1946): orthonormal frame -> UT3Frame.is_orthogonal (JOINT) | utv_oblique_gauge_projection masks frame and coordinates on entry only (utv_operations.py:825-846) |
| gauge_residual | 1957 | utv_gauge_residual | JOINT-IF-JUNK | NONE | - | (utv_operations.py:891-909) |
| is_gauged | 1967 | gauge_residual | JOINT-IF-JUNK | NONE | - |  |
| coordinate_dot | 1980 | utv_corewise_inner | JOINT-IF-JUNK | NONE | check_numerical_properties (2003): same frame | where(real, x, 0) (utv_operations.py:595-600) |
| coordinate_norm | 2006 | _utv_corewise_norm | JOINT-IF-JUNK | NONE | - | (618-621) |
| normalized | 2012 | _gauged, coordinate_norm | JOINT-IF-JUNK | SAME | orthonormal frame |  |
| allclose | 2038 | _gauged x2, coordinate_norm, __sub__ | JOINT-IF-JUNK | NONE | orthonormal frame; same frame |  |
| probe | 2071 | utv_sampling.utv_probe | HOST | NONE | require_concrete_masks; open right refused | note S |
| apply | 2131 | utv_sampling.utv_apply | HOST | NONE | require_concrete_masks | note S |
| entries | 2174 | utv_sampling.utv_entries | HOST | NONE | require_concrete_masks | note S |
| align_augmented | 2211 | uniform_augmented_frames.utv_align_augmented_frame | HOST | F(MASKS) | both mask sets must count an orthogonal representation with boundary bonds 1; store containment; 'transport and truncate'; equal layout within sharing group (uniform_augmented_frames.py:895-933) | OUTPUT WIDTHS from max completion counts (935-937); returns (frame, movement) |
| to_t3tangent | 2269 | _to_ragged | HOST | NONE | - |  |
| from_t3tangent | 2288 | _from_ragged -> _packed_frame | SPLIT | F(MASKS) | class, pads cover |  |

### UT3Cotangent

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| pair | 2339 | v._gauged; _coordinate_dot | JOINT-IF-JUNK | NONE | check_numerical_properties (2365): orthonormal frame (self), same frame |  |
| coordinate_dot | 2368 | utv_corewise_inner | JOINT-IF-JUNK | NONE | same frame (2375) |  |
| allclose | 2378 | utv_orthogonal_gauge_projection, coordinate_norm | JOINT-IF-JUNK | NONE | orthonormal frame; same frame (2389) | utv_operations.py:739-755 |
| to_t3cotangent | 2400 | _to_ragged | HOST | NONE | - |  |
| from_t3cotangent | 2406 | _from_ragged | SPLIT | F(MASKS) | class, pads cover |  |

### uniform_tangent_vectors module functions

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| ut3_orthogonal_representations | 2420 | ufv_conversions.ut3_orthogonal_representations | JOINT | F(MASKS) | check_numerical_properties (2444): orthogonal(tt[d-1]) when already_left_orthogonal | pad-safe sweep; output masks from rank recurrence, end legs = input's (ufv_conversions.py:129-151); gappy masks re-ordered first if already_left_orthogonal (129-130) |
| ut3svd_orthogonal_representations | 2449 | x.t3svd, ut3_orthogonal_representations | HOST | F(MASKS) | as t3svd | returns (base point, svals, svals) |
| ufv_aligned_augmented_frame | 2576 | uniform_augmented_frames.ufv_aligned_augmented_frame | JOINT | F(MASKS) | targets contain old ranks and fit level_widths; boundary ranks 1 (uniform_augmented_frames.py:1284-1295) | output widths = level_widths (static, 1315-1316); mask counts choose early returns (1297-1301); movement's length depends on data (1316), masks do not |

### _UniformCorewiseCoordinates (inherited)

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| __post_init__ / validate | 458,464 | match_types | SPLIT | NONE | shapes only |  |
| tucker_coordinates / tt_coordinates | 471,475 | - | DATA | NONE | - |  |
| data | 479 | - | SPLIT | NONE | - | coords + shape + masks.data |
| d / stack_shape / contains_jax / data_size | 494-507 | - | DATA | NONE | - |  |
| __repr__ | 528 | - | MASKS | NONE | - |  |
| to_jax / to_numpy / copy | 536-544 | - | DATA | SAME | - |  |
| __add__ / __sub__ | 574,589 | cw.corewise_add/sub | DATA | SAME (left's) | class and supercore SHAPES only (570-572); masks and shape of the two are NOT compared |  |
| __mul__ / __truediv__ / __neg__ | 604-629 | cw.corewise_scale | DATA | SAME | scalar |  |
| allclose | 635 | _coordinate_dot -> utv_corewise_inner | JOINT-IF-JUNK | NONE | shapes only; uses each side's own masks | (652-656) |
| zeros | 659 | xnp.zeros | DATA | SAME (x's) | - | widths from x's arrays (666-668); x.shape and x.masks carried |
| save | 670 | ufv_save | SPLIT | NONE | - |  |
| load | 678 | ufv_load | SPLIT | F(MASKS) | file kind |  |
| unstack | 687 | ut3_operations.ut3_unstack(coords+(shape,_full_masks)) | SPLIT | F(MASKS) | - | masks broadcast over K, then unstacked (512-517, 690-692) |
| stack | 695 | ut3_operations.ut3_stack | SPLIT | F(MASKS) | equal padded shapes and shape (702-704) |  |

### UT3CorewiseTangent

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| coordinate_dot | 763 | utv_corewise_inner | JOINT-IF-JUNK | NONE | shapes only; only self's masks used (631-633) |  |
| coordinate_norm | 831 | _coordinate_dot | JOINT-IF-JUNK | NONE | - |  |
| to_t3corewisetangent | 797 | _to_ragged: ut3_to_t3 | HOST | NONE | - |  |
| from_t3corewisetangent | 803 | _from_ragged: ut3_corewise_from_t3 | JOINT | SAME (x's) | point's real ranks must be the same on every stack element and equal the directions' core shapes, ValueError (ut3_conversions.py:200-208) | entries gathered into the point's real slots (maybe gappy) by host indices (212-223) |

### UT3CorewiseCotangent

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| pair | 864 | utv_corewise_inner | JOINT-IF-JUNK | NONE | shapes only |  |
| to_t3corewisecotangent | 880 | _to_ragged | HOST | NONE | - |  |
| from_t3corewisecotangent | 886 | _from_ragged | JOINT | SAME (x's) | as from_t3corewisetangent |  |

### UT3Weights

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| supercores | 338 | - | DATA | NONE | - |  |
| data | 346 | - | SPLIT | NONE | - |  |
| d / n / r / stack_shape | 366-381 | - | DATA | NONE | - |  |
| tucker_ranks / tt_ranks | 387,392 | mask.sum | MASKS | NONE | - |  |
| validate / __post_init__ | 397,403 | match_types | SPLIT | NONE | shapes only |  |
| __repr__ | 406 | - | DATA | NONE | - | array shapes only |
| has_shared_tucker_weights | 411 | weights_backend.ut3_tucker_weights_shared | JOINT-IF-JUNK | NONE | group Tucker masks equal (weights_backend.py:1646) | weights*mask (1649) |
| reciprocal | 444 | ut3_reciprocal_weights | JOINT | SAME | - | zero padding would give 1/0: where(mask, ...) is needed (weights_backend.py:537-543) |
| sqrt | 451 | ut3_sqrt_weights | JOINT | SAME | - | same code path; on values alone sqrt(0)=0 would do, but the mask also keeps the gradient finite (538) |
| concatenate | 456 | ut3_concatenate_weights | SPLIT | F(MASKS) | - | (weights_backend.py:667-671) |
| kronecker | 478 | ut3_kronecker_weights | SPLIT | F(MASKS) | - | masks kron'ed like arrays (744-749) |
| allclose | 501 | cw.corewise_stack_dot(mask=self.masks.data) | JOINT-IF-JUNK | NONE | other's masks NOT compared (520) |  |
| corewise_equal | 527 | cw.corewise_equal | JOINT | NONE | compares mask values (534) |  |
| from_ut3svd | 539 | x.t3svd | HOST | F(MASKS) | as t3svd; n/r only grow (575-579) | takes the t3svd masks |
| reverse | 594 | - | SPLIT | F(MASKS) | - |  |
| unstack | 608 | stacking.unstack | SPLIT | F(MASKS) | - |  |
| stack | 616 | stacking.stack | SPLIT | F(MASKS) | same d,n,r (639-641) |  |
| from_t3weights | 648 | t3weights_to_ut3weights | SPLIT | F(MASKS) | pads cover |  |
| to_t3weights | 667 | ut3weights_to_t3weights | HOST | NONE | - | boolean indexing |

### UT3FrameWeightsMasks

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| __post_init__ | 906 | - | MASKS | NONE | - |  |
| data | 914 | - | MASKS | NONE | - | (down, up, left, right) |
| __hash__/__eq__ (inherited) | common.py:691,694 | ValueHashedMasks | MASKS | NONE | - |  |

### UT3FrameWeights

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| supercores | 974 | - | DATA | NONE | - |  |
| data | 985 | - | SPLIT | NONE | - |  |
| d / nD / nU / rL / rR / stack_shape | 1007-1027 | - | DATA | NONE | - |  |
| down_ranks / up_ranks / left_ranks / right_ranks | 1033-1045 | mask.sum | MASKS | NONE | - |  |
| validate / __post_init__ | 1049,1055 | match_types | SPLIT | NONE | shapes only |  |
| __repr__ | 1058 | - | DATA | NONE | - |  |
| reciprocal | 1064 | ufv_reciprocal_weights | JOINT | SAME | - | weights_backend.py:1130-1134 |
| sqrt | 1071 | ufv_sqrt_weights | JOINT | SAME | - | as UT3Weights.sqrt |
| concatenate | 1076 | ufv_concatenate_weights | SPLIT | F(MASKS) | - |  |
| kronecker | 1104 | ufv_kronecker_weights | SPLIT | F(MASKS) | - |  |
| from_ut3weights | 1134 | ufv_weights_from_ut3_weights | SPLIT | F(MASKS) | - | masks sliced (weights_backend.py:1086) |
| from_t3frameweights | 1165 | t3frameweights_to_ut3frameweights | SPLIT | F(MASKS) | pads cover |  |
| allclose | 1186 | cw.corewise_stack_dot(mask=self.masks.data) | JOINT-IF-JUNK | NONE | other's masks NOT compared |  |
| corewise_equal | 1210 | cw.corewise_equal | JOINT | NONE | compares mask values |  |
| to_t3frameweights | 1220 | ut3frameweights_to_t3frameweights | HOST | NONE | - |  |

### experimental/weights.py module functions (uniform paths)

| method | line | backend | class | out masks | checks | notes |
|---|---|---|---|---|---|---|
| ut3_absorb_weights | 1321 | weights_backend.ut3_absorb_weights | DATA | SAME (x's) | static shape match only; the weights' masks are ignored | einsums only (weights_backend.py:483-496) |
| ut3_weighted_norm | 1339 | ut3_weighted_norm -> ut3_norm | JOINT | NONE | as norm | uses x's masks; weights' masks ignored |
| ut3_weighted_inner | 1358 | ut3_weighted_inner -> ut3_inner | JOINT | NONE | as inner |  |
| absorb_weights (UT3Tangent path) | 1401 | ufv_absorb_weights | DATA | SAME (v's frame) | - | passes v._coordinate_masks; the body does not use them (weights_backend.py:1031-1041) |
| weighted_norm (UT3Tangent path) | 1429 | ufv_weighted_norm -> utv_corewise_inner | JOINT-IF-JUNK | NONE | - |  |
| weighted_inner (UT3Tangent path) | 1442 | ufv_weighted_inner -> utv_corewise_inner | JOINT-IF-JUNK | NONE | check_numerical_properties (1450) |  |

## Counts per class

Method names, per class (inherited methods counted once, under the base).

| class group | DATA | MASKS | SPLIT | JOINT-IF-JUNK | JOINT | HOST | total |
|---|---|---|---|---|---|---|---|
| UT3Masks | 0 | 4 | 0 | 0 | 0 | 0 | 4 |
| UniformTuckerTensorTrain | 14 | 12 | 13 | 4 | 14 | 16 | 73 |
| UT3FrameMasks | 0 | 4 | 0 | 0 | 0 | 0 | 4 |
| UT3Frame | 15 | 12 | 11 | 2 | 4 | 4 | 48 |
| UT3BasePoint | 10 | 3 | 12 | 3 | 2 | 2 | 32 |
| _UniformCoordinatesAtFrame (inherited by UT3Tangent, UT3Cotangent) | 21 | 4 | 10 | 0 | 0 | 0 | 35 |
| UT3Tangent | 0 | 0 | 1 | 8 | 1 | 6 | 16 |
| UT3Cotangent | 0 | 0 | 1 | 3 | 0 | 1 | 5 |
| uniform_tangent_vectors module functions | 0 | 0 | 0 | 0 | 2 | 1 | 3 |
| _UniformCorewiseCoordinates (inherited) | 15 | 1 | 7 | 1 | 0 | 0 | 24 |
| UT3CorewiseTangent | 0 | 0 | 0 | 2 | 1 | 1 | 4 |
| UT3CorewiseCotangent | 0 | 0 | 0 | 1 | 1 | 1 | 3 |
| UT3Weights | 6 | 2 | 9 | 2 | 3 | 2 | 24 |
| UT3FrameWeightsMasks | 0 | 4 | 0 | 0 | 0 | 0 | 4 |
| UT3FrameWeights | 8 | 4 | 7 | 1 | 3 | 1 | 24 |
| experimental/weights.py module functions (uniform paths) | 2 | 0 | 0 | 2 | 2 | 0 | 6 |
| **all** | 91 | 50 | 71 | 29 | 33 | 35 | 309 |

## Surprises

**New masks that depend on numerical array values (F(DATA)): none found** on any followed path. Ranks come from mask
counts, caps and `shape` (`ranks.compute_*`; e.g. ut3_svd.py:149-151, 289). The frontend `t3svd` takes rank caps only.
The one data-dependent output size seen is the `movement` array of `ufv_aligned_augmented_frame`
(uniform_augmented_frames.py:1316).

Mask values determine an array SHAPE:
- `t3svd` cuts the padded widths to the largest new rank (ut3_svd.py:163-169); so do `ut3svd_orthogonal_representations`,
  `UT3Weights.from_ut3svd`.
- `rank_adjustment_sweep` likewise (ut3_svd.py:301-305).
- `UT3BasePoint.augmented` (uniform_augmented_frames.py:260-262) and `UT3Tangent.align_augmented` (935-937): widths from
  the largest completion count.
- every 'open' boundary leg: `ut3_end_slots` returns k = mask count (ut3_masking.py:120-127); used by `to_dense` and sampling.
- all conversions to ragged.

Mask values choose a code path:
- `_real_slots_first`: returns early unless some mask has a gap (ut3_masking.py:190-193); called by `t3svd`,
  `rank_adjustment_sweep`, `ut3_orthogonal_representations(already_left_orthogonal=True)`.
- `rank_adjustment_sweep`: extra down-orthogonalization if some n_i > N_i (ut3_svd.py:231-232).
- `augmented`: structurally-zero old point -> empty frame, or ValueError if the stack mixes (V:2553-2560).
- `utv_align_augmented_frame`: whether old end blocks are empty (uniform_augmented_frames.py:956-957).
- `ufv_aligned_augmented_frame`: early returns by comparing target store counts with mask counts (1297-1301).

Mask values are compared between two objects:
- concatenate seams: ut3_operations.py:397-401, ufv_operations.py:491-496.
- corewise direction vs point: corewise_vectors.py:933-936 (`pushforward`, all `*_corewise_tangent/_hessian` methods via
  tucker_tensor_train._core_directions:69-71; also manifold.py:1498 and fitting.py:564, not followed).
- `corewise_equal` (T3, UT3Weights, UT3FrameWeights).
- open legs / shared legs: per-element real lengths (ut3_linalg.py:196-199, 391-394).
- sharing groups: equal Tucker masks across modes (sharing.py:959-964; uniform_augmented_frames.py:274-277, 928-933).
- `augmented`, `at_augmented_frame`, `align_augmented`: rank containment/layout.

Masks are hashed:
- `ValueHashedMasks` (common.py:666-699): `UT3Masks`, `UT3FrameMasks`, `UT3FrameWeightsMasks`.
- jax pytree aux_data: UniformTuckerTensorTrain (U:2352-2356, with `shape`), UT3Frame (V:2476-2483); base point/tangent/
  cotangent carry the frame as a child (V:2487-2492); UT3 corewise classes keep shape+masks as aux (C:947 on);
  UT3 weights keep masks as aux (W:1465-1466).
- engine compiled-program key (sampling_variables.py:3483, lru_cache 2208): a new mask set is a new program.
- `ut3_norm` / `ut3_inner` on jax build a `custom_jvp` closure over shape and masks (ut3_linalg.py:602-654, 691-692, 766-767).

Other things worth knowing:
- The same-frame guard compares neither masks nor shape (note F).
- Corewise `+ - allclose coordinate_dot pair` never compare the two operands' masks; the left operand's are used
  (C:548-572, 631-633). Frame/base-point/weights `allclose` likewise do not compare masks.
- `ufv_absorb_weights` takes masks it does not use; `ut3_absorb_weights` ignores the weights' masks.
- `UT3Frame.data_size` counts padded entries; `UniformTuckerTensorTrain.data_size` counts real ones.

## Same masks required (methods taking two objects)

| method | what must agree | how checked |
|---|---|---|
| UT3Tangent/UT3Cotangent `+ -`, `stack_tangents` | same frame | note F: masked supercores only; masks not compared; skipped if same object / unsafe / traced |
| `coordinate_dot`, `pair`, `allclose` (tangent, cotangent), `weighted_inner` | same frame | `check_numerical_properties` -> `_require_equal_frames` (note F); safe mode only |
| UT3Corewise* `+ - allclose coordinate_dot pair` | (assumed) same masks | only supercore shapes (C:570-572) |
| `pushforward`, `*_corewise_tangent`, `*_corewise_hessian` | direction masks == point masks broadcast over K | np.array_equal, every mode (C:933-936) |
| `concatenate` (UT3, UT3Frame, UT3BasePoint, UT3Tangent/Cotangent) | seam end masks | np.array_equal slot by slot |
| `UniformTuckerTensorTrain + -`, `sum_stack` | boundary-leg SIZES only (slots may differ) | ut3_linalg.py:196-199 |
| `inner` with 'open' legs | boundary real lengths only | ut3_linalg.py:391-394 |
| `direct_sum`, `UT3Weights/UT3FrameWeights concatenate, kronecker` | nothing (masks combine like the arrays) | - |
| `ut3_absorb_weights`, `ut3_weighted_norm/inner` | (assumed) weights' masks == x's | shapes only; weights' masks ignored |
| `absorb_weights`, `weighted_norm/inner` (tangent) | (assumed) weights' masks == frame's | shapes only |
| `UniformTuckerTensorTrain.allclose` | nothing on ranks | padding squashed; difference formed through masks |
| `UT3Frame.allclose`, `UT3BasePoint.allclose`, `UT3Weights/UT3FrameWeights.allclose` | (assumed) same masks | not compared (weights use self's masks for both) |
| `corewise_equal` (UT3, weights) | masks equal or False | compared |
| `at_augmented_frame` | frame holds the point's ranks | counts only (uniform_augmented_frames.py:382-385) |

## Mask holder classes: what the frontend reads

- `UT3Masks` (U:411-439): methods `__post_init__`, `data`, inherited `__hash__`/`__eq__`. Frontend reads
  `.tucker_edge_mask` / `.tt_edge_mask` (tucker_ranks, tt_ranks in U:526, 531 and W:389, 394) and `.data` (U.data,
  corewise_equal, corewise `data`/`_full_masks`/`_coordinate_masks`/`_require_at_point`, UT3Weights). The object itself is
  passed along unchanged by apply_masks, to_jax, to_numpy, copy, `_cotangent`, corewise `_like`/zeros/`_from_ragged`.
  Constructed in: U `_from_data` 2333, unstack 2124, stack 2150; V `to_ut3` (1064, 1876), `_ut3_from_data` 859;
  C load/unstack/stack; W `_weights_from_data` 697, from_ut3svd 588.
- `UT3FrameMasks` (V:52-84): same method set. Frontend reads the four `.down_mask/.up_mask/.frame_left_mask/
  .frame_right_mask` (rank properties V:249-261) and `.data` (UT3Frame.data, `_coordinate_masks` V:841, save paths,
  `unit` V:1651). Constructed in `_frame_of` (V:107) and `from_t3frame` (V:427).
- `UT3FrameWeightsMasks` (W:895-922): same; read as `.down_mask` etc. (W:1034-1046) and `.data`.

## Not covered

PackedVectors (excluded by the task). Private helpers except where a public method is a wrapper of one. Ragged
weights classes. `manifold.py`, `fitting.py`, geometries and optimizers (not frontend classes in scope). Internals of
`pad_safe_svd`, `ut3svd_supercores`, `_ut3svd_shared_supercores`, `_reduce_left_to_right`'s supercore kernels, the
alignment kernels, and the engine's sampling steps were not read; "padded shapes static" for the orthogonalizations is
from reading their callers, not the kernels.
