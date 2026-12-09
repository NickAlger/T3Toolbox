# M2: the uniform frontend mapped onto the design

Area: `t3toolbox/uniform_frame_variations_format.py` (UFV, 1713 lines) and `t3toolbox/uniform_manifold.py` (UM, 1249
lines). Line numbers are today's. Members were listed with `ast` (every class, method, field, module function and
constant in the two files; 217 rows of `functions.csv` touch them) and each was read. Facts checked by snippet are
marked (run).

Notation. `e0` is the one-hot mask of width `w` with only slot 0 real (the boundary bond). `left`, `right` are the
frame's stored masks, length `d − 1` under the design, `(d−1,)+C+(rL,)`, `(d−1,)+C+(rR,)`. "BL" = `(e0,) + left`
(length `d`, the left-leg masks of sites `0 … d−1`); "BR" = `right + (e0,)` (length `d`, the right-leg masks of sites
`0 … d−1`). In a frame of today built with `squash_tails=True`, BL equals `frame_left_mask[:-1]` and BR equals
`frame_right_mask[1:]` exactly (run: `d = 3`, `left = [[1,0],[1,1],[1,1],[1,0]]`, both boundary rows `[1,0]`).

---

## 0. The masks under the design, leg by leg

Each core and coordinate of a uniform frame is a padded array; its real entries are the outer product of one mask per
leg. Under the design (SPEC §2 shapes, §6 masks):

| Object | Shape (after `C`) | Leg 1 | Leg 2 | Leg 3 |
|---|---|---|---|---|
| `D[i]`, `i = 0…d−1` | `(nD, N)` | `down[i]` | `shape[i]` prefix (from the static `shape`) | |
| `U[i]`, `i = 0…d−1` | `(rL, nU, rR)` | BL[i]: `e0` for `i = 0`, else `left[i−1]` | `up[i]` | BR[i]: `right[i]` for `i ≤ d−2`, `e0` for `i = d−1` |
| `L[e]`, `e = 0…d−2` (site `e`) | `(rL, nD, rL)` | BL[e]: `e0` for `e = 0`, else `left[e−1]` | **`down[e]`** | `left[e]` |
| `R[e]`, `e = 0…d−2` (site `e+1`) | `(rR, nD, rR)` | `right[e]` | **`down[e+1]`** | BR[e+1]: `right[e+1]` for `e ≤ d−3`, `e0` for `e = d−2` |
| `V[i]` (coordinate, and `Vc[i]`) | `(nU, N)` | `up[i]` | `shape[i]` prefix | |
| `H[i]` (coordinate, and `Hc[i]`) | `(rL, nD, rR)` | BL[i] | `down[i]` | BR[i] |
| point `x` as UT3 (`to_ut3` of a base point) | Tucker `(n, N)`, TT `(r, n, r)` | Tucker: `down[i]`, `shape[i]`; TT mask `(e0,) + left + (e0,)` (length `d + 1`) | | |

The six boundary legs the session listed (design record line 295) are exactly the `e0` entries above: `L[0]` left,
`R[d−2]` right, `U[0]` left, `U[d−1]` right, `H[0]` left, `H[d−1]` right (and the centers'). The rows marked bold are
a hazard the SPEC does not mention: today one `down` mask array of length `d` masks the mode leg of every slice of both
`L_sc` and `R_sc` (`ufv_masking.ufv_apply_frame_masks`, `DM_t`, lines 125, 129-130); under the design `L_sc` takes
`down[:-1]` and `R_sc` takes `down[1:]`.

`e0` needs a padded width of at least 1 on both TT legs. At `d = 1`, `L_sc` and `R_sc` have zero slices and the masks
`left`, `right` have shape `(0,)+C+(r,)`; `rL` and `rR` are still readable from the trailing axes of the empty arrays,
but must be at least 1 (see gap G4).

The one backend function the SPEC asks for already exists: `ufv_masking.ufv_variation_masks(frame_masks)`
(`ufv_masking.py:27-37`), today `(down, up, left[:-1], right[1:])`. Its body becomes `(down, up, BL, BR)`; it is
host numpy and pure. Its frontend twin `UT3Variations._variation_masks_of` (UFV:990-995) goes.

---

## 1. The mapping table

Fates: **same** · **inside** · **signature** · **moves** · **renamed** · **merges** · **leaves** (SPEC §9 reason) ·
**new** · **undecided**. "lib" in the callers column means callers in `t3toolbox/` outside these two files; "tests"
means only tests and doctests call it.

### 1.1 `UT3FrameMasks` (UFV:48-76)

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `UT3FrameMasks` UFV:49 | the frame's static rank structure; value-hashed jit aux | inside | `UT3FrameMasks(down_mask, up_mask, frame_left_mask, frame_right_mask)` | `left`, `right` become `(d−1,)+C+(r,)`: internal bonds only | lib: `fitting.py:979, 982`; every `UT3Frame` |
| fields `down_mask`, `up_mask` UFV:60-61 | Tucker-edge masks | same | | | |
| fields `frame_left_mask`, `frame_right_mask` UFV:62-63 | TT-bond masks | inside | `(d−1,)+C+(rL,)`, `(d−1,)+C+(rR,)` | comments `(d+1,)` → `(d−1,)`; the `frame_` prefix existed to tell them from the variation masks, which go (a rename-slice question, not decided here) | |
| `__post_init__` UFV:65 | read-only copies (the jit key is cached) | same | | | |
| `data` UFV:74 | the four masks | same | | | |

### 1.2 `UT3Frame` (UFV:79-543)

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `UT3Frame` UFV:80 | the uniform frame | inside | `UT3Frame(D_sc, U_sc, L_sc, R_sc, shape, masks)` | `L_sc`, `R_sc` have `d − 1` slices; holds no part of the point | lib: many (fitting, shared_geometry, optimizers, backend docstrings) |
| docstring example UFV:89-108 | | inside | | `left`, `right` built with `d − 1` slices; masks `(d−1, r)` | doctest |
| fields UFV:110-115 | the four supercores, `shape`, `masks` | inside | `L_sc: (d−1,)+C+(rL, nD, rL)`, `R_sc: (d−1,)+C+(rR, nD, rR)` | comments | |
| `data` UFV:118 | `(D, U, L, R, shape, masks.data)` | same | | layout unchanged; `L`, `R` shorter | |
| `d` UFV:133 | number of sites | same | read off `D_sc` | (must not be read off `L_sc`) | |
| `N`, `nD`, `nU` UFV:137-146 | padded widths | same | | | |
| `rL`, `rR` UFV:149-154 | padded TT widths | inside | `L_sc.shape[-1]`, `R_sc.shape[-1]` | still readable at `d = 1` (empty leading axis); must be ≥ 1 | |
| `stack_shape` UFV:157 | `C` | same | | | |
| `uniform_structure` UFV:161 | `(d, N, nD, nU, rL, rR, C)` | same | | | lib: `uniform_tucker_tensor_train.py:486`, `ufv_conversions.py:388` |
| `uniform_variation_shapes` UFV:173 | padded coordinate shapes | renamed | `coordinate_shapes` (SPEC §3.1 renames `variation_shapes`; the uniform name is not given) | none | lib: `ufv_operations.py:79` |
| `down_ranks`, `up_ranks` UFV:184-189 | ranks from masks | same | | | |
| `left_ranks`, `right_ranks` UFV:192-197 | TT ranks from masks | inside | `(d−1,)+C` | length `d+1` → `d−1` (internal bonds only, SPEC §3.1) | |
| `structure` UFV:200 | `(shape, down, up, left, right, C)` | inside | | left/right shorter | UM:222 |
| `apply_masks` UFV:214 | zero the padding of the frame | same (noted, §4) | | body: `ufv_apply_frame_masks` changes (BL/BR, `down[:-1]`/`down[1:]`) | UFV:384; tests |
| `orthogonality_residual` UFV:225 | per-`C` max orthonormality defect | inside | | "all cores of all four stores; no exceptions" (SPEC §3.1): today's backend exempts the carriers (`ufv_operations.py:300-303`) | |
| `padded` UFV:233 | hint-free padded frame, block layout | moves | `UT3BasePoint.padded(x_old, tucker_ranks, tt_ranks, sharing=None, seed=…) -> (UT3BasePoint, (Na, Rb))` | needs centers in block layout: no backend function makes them today (gap G11) | tests, docs |
| `is_orthogonal` UFV:274 | predicate | same | | | |
| `minimal_ranks` UFV:281 | per-`C` structural minimal ranks | leaves (SPEC §9: `T3Frame.minimal_ranks` one-liner) | `ranks.compute_minimal_ranks(F.shape, F.down_ranks, pad1(F.left_ranks))` where `pad1` puts 1 at both ends | today passes `left_ranks` (`d+1`) as `tt_ranks`; the replacement must re-attach the boundaries (not a one-liner: gap G6) | tests |
| `has_minimal_ranks` UFV:287 | predicate | inside | `UT3Frame.has_minimal_ranks` | compares `left == right` over `d−1`; compares `left` with `mn_tt[1:-1]` (today over `d+1` including the two boundary bonds) | tests |
| `has_numerically_minimal_ranks` UFV:297 | `is_orthogonal & has_minimal_ranks` | leaves (one-liner, SPEC §9) | `F.is_orthogonal(atol) & F.has_minimal_ranks` | | tests |
| `consistency_residual` UFV:306 | `‖T(D,L) − T(D,R)‖` | moves | `UT3BasePoint.consistency_residual` | compares the centers against the frame, not the two carriers | lib: `fitting.py:1126` (on a ragged or uniform frame) |
| `is_consistent` UFV:314 | predicate | moves | `UT3BasePoint.is_consistent(rtol)` | | |
| `allclose` UFV:322 | today: same BASE POINT (`to_ut3` difference) | inside | `UT3Frame.allclose(other, rtol, atol) -> NDArray  # shape=C` | meaning changes to numerical equality of the masked cores (SPEC §3.1); the base-point meaning moves to `UT3BasePoint.allclose` | tests |
| `from_t3frame` UFV:346 | ragged → uniform packing | inside | | backend `t3frame_to_ut3frame` packs `d − 1` left/right cores; boundary legs (size 1 in ragged) land in slot 0 | tests; `from_t3tangent` |
| `corewise_equal` UFV:369 | bitwise on real slots | leaves (bitwise, SPEC §9) | `allclose`, or `np.array_equal` on masked `.data` | | UM:290; tests |
| `to_t3frame` UFV:380 | uniform → ragged (tree when stacked) | inside | | leaf structure `((None,)*d,)*4` → `(d, d, d−1, d−1)`; backend slices boundary legs to width 1 (no mask to count them) | UM:516; tests |
| `from_ut3` UFV:393 | `ut3_orthogonal_representations(x)[0]` | leaves (retyped, as `T3Frame.from_t3`) | `MANIFOLD.base_point(x).frame` or `ut3_orthogonal_representations(x).frame` | | UFV:422, 436; UM:972 |
| `to_ut3` UFV:398 | the point as `(D, R)` with `frame_right_mask` | moves | `UT3BasePoint.to_ut3() -> UniformTuckerTensorTrain` (left-canonical: `D`, then `L[0…d−2]` then `Hc[d−1]`) | assembling one TT supercore from `L_sc` `(rL,nD,rL)` and `Hc_sc[d−1]` `(rL,nD,rR)` needs the last slice re-padded on its boundary leg `rR → rL`; TT mask `(e0,)+left+(e0,)` (gap G3) | lib: `shared_geometry.py:384` (on a tangent) |
| `to_dense` UFV:406 | dense base point | leaves (point; one-liner of `to_ut3`) | `b.to_ut3().to_dense()` | | tests |
| `reverse` UFV:410 | mode reversal, L↔R swap | inside | | backend: new `L[e]` = old `R[d−2−e]` legs swapped (index `d−2−e`, not `d−1−e`); masks likewise | UM:554 |
| `orthogonalize` UFV:418 | `from_ut3(to_ut3())` | leaves (point; one-liner) | `ut3_orthogonal_representations(b.to_ut3())` | | tests |
| `random_orthogonal` UFV:425 | frame of a random UT3 | leaves (SPEC §9) | `ut3_orthogonal_representations(UniformTuckerTensorTrain.randn(...)).frame` | | UM:1001; tests |
| `random_orthogonal_like` UFV:439 | same structure, random | leaves (SPEC §9) | as above with `F.shape, F.down_ranks, pad1(F.left_ranks), stack_shape=F.stack_shape` | today passes `left_ranks` (`d+1`) as `tt_ranks`; the replacement needs `pad1` | tests |
| `save`, `load` UFV:445-453 | `.npz` | inside | | backend `ufv_save/ufv_load` store `d−1` slices | tests |
| `supercores`, `contains_jax`, `to_jax`, `to_numpy`, `copy`, `__repr__` UFV:457-483 | housekeeping | same | | | |
| `validate` UFV:485 | structural shape check | inside | | `L_sc`, `R_sc`, `left`, `right` expected `(d−1,)+…`; add `rL ≥ 1`, `rR ≥ 1` (a boundary needs one slot) | `__post_init__`; UM:140 |
| `__post_init__` UFV:527 | validate | same | | | |
| `unstack`, `stack` UFV:530-543 | the `C` stack | inside | | `ufv_leaf_structure(d, 4)` assumes four stores of length `d`; becomes `(d, d, d−1, d−1)` | tests |
| `data_size` (ragged has it) | | undecided | | SPEC §3.1 lists it; `UT3Frame` has none today | |
| `probe_transpose`, `apply_transpose`, `entries_transpose` | `Jᵀ: Y → T*` at this frame | new (moved from `UT3Tangent`) | `UT3Frame.probe_transpose(ww: PackedVectors, c: PackedVectors, order=(), sum_over_samples=True) -> UT3Cotangent`; `apply_transpose(ww: PackedVectors, c: NDArray, …)`; `entries_transpose(index: NDArray, c: NDArray, …)` | see 1.6 | |
| `tangent_space_dimension` | | undecided (see G6) | candidate `UT3Frame.tangent_space_dimension -> int or NDArray  # shape=C` | per-`C` host loop with `pad1` | |

### 1.3 `UT3VariationsMasks` and `UT3Variations` (UFV:546-1013)

All leave: SPEC §9 ("coordinates are plain arrays"). The table says what replaces each member.

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `UT3VariationsMasks` UFV:547 (+fields 554-557, `__post_init__` 559, `data` 568) | variation masks, `K`-fold, value-hashed aux | leaves | the slot masks `ufv_variation_masks(frame.masks.data)` = `(down, up, BL, BR)`, stack `C`, broadcast over `K` where an array op needs it | no `K`-fold copy (today `__post_init__` materializes the broadcast view: run, `(3, 3, 2)` for `K = (3,)`); still needed by `UT3FrameWeights` (G12) | UFV:1241, 1446; UM:69 |
| `UT3Variations` UFV:575, fields 602-605 | coordinates with masks | leaves | `UT3Tangent(frame, (V_sc, H_sc))` / `UT3Cotangent(frame, (V_sc, H_sc))` | | lib: `fitting.py:729`; `__init__.py:35, 69` |
| `d`, `N`, `nD`, `nU`, `rL`, `rR`, `stack_shape`, `uniform_structure`, `uniform_variation_shapes` UFV:608-654 | read off the supercores | leaves | the frame's | | |
| `down_ranks`, `up_ranks`, `variation_left_ranks`, `variation_right_ranks`, `structure` UFV:659-687 | ranks of the slot masks | leaves | the frame's | `variation_left_ranks` = BL sums (a boundary counts 1) | |
| `data` UFV:690 | `(V, H, shape, masks)` | leaves | `UT3Tangent.data = (frame.data, (V_sc, H_sc))` | | many backend `utv_*` take this 4-tuple (§5) |
| `allclose` UFV:698 | masked coordinate comparison | merges | `UT3Cotangent.allclose` (coordinates); `UT3Tangent.allclose` gauges first | masks from the frame | tests |
| `corewise_equal` UFV:726 | bitwise | leaves (bitwise) | | | UM:291 |
| `apply_masks` UFV:737 | zero coordinate padding | leaves (noted, §4) | `ufv_apply_variations_masks((V, H, F.shape, slot masks))` | | UFV:767; tests |
| `from_t3variations`, `to_t3variations` UFV:744-772 | cross-layer packing | merges | `UT3Tangent.from_t3tangent` / `to_t3tangent`; cotangent and base-point twins undecided (G20) | backend packers return bare supercores; masks no longer produced | UM:516, 546 |
| `supercores`, `contains_jax`, `to_jax`, `to_numpy`, `copy`, `__repr__`, `validate`, `__post_init__` UFV:776-831 | housekeeping | leaves | on the tangent / cotangent | | |
| `unstack`, `stack` UFV:833-846 | stack of variations | leaves | `stack_tangents`/`unstack_tangents` (`K`), `stack_frame`/`unstack_frame` (`C`) | | |
| `_check_same_tangent_structure` UFV:849 | structure + masks equal | merges | `UT3Tangent._check_same_frame` (structural part) | compares frame masks, not variation masks (G15) | |
| `__add__`, `__sub__`, `__mul__`, `__rmul__`, `__neg__` UFV:864-886 | elementwise on supercores | merges | the tangent's and cotangent's operators | | UM:275, 281, 296, 301 |
| `reverse` UFV:888 | reverse coordinates | merges | inside `UT3Tangent.reverse` | backend `ufv_variations_reverse` on bare arrays | UM:554 |
| `save`, `load` UFV:895-903 | the only persistence of uniform coordinates | leaves | **no replacement in the SPEC for the uniform layer** (G7) | | tests |
| `sum_stack` UFV:905 | sum over any stack axes, masks OR'd | leaves (summing over `C` adds coordinates at different frames: meaningless) | `UT3Tangent.sum_tangents` over `K` | | |
| `_filled` UFV:914 | randn/zeros builder with `zero_padding` | leaves | | | |
| `zeros` UFV:936 | zero variations, default all-True masks | leaves | `UT3Tangent.zeros(frame, K)` | | |
| `randn` UFV:949 | raw N(0,1), `zero_padding` | leaves | by hand: `UT3Tangent(F, tuple(randn(*((d,)+K+F.stack_shape+s[1:])) for s in F.coordinate_shapes))` (G8) | | |
| `unit` UFV:963 | unit variation | merges | `UT3Tangent.unit(frame, index)` | | UM:774 |
| `_variation_masks_of` UFV:990 | frame masks → variation masks (`left[:-1]`, `right[1:]`) | merges | `ufv_masking.ufv_variation_masks` | body: BL/BR | UM:756, 773, 916; `fitting.py:725` |
| `zeros_like`, `randn_like` UFV:998-1013 | from a frame or variations | leaves | `UT3Tangent.zeros(frame)`; raw randn by hand | | |
| `check_ufv_pair` UFV:1016 | frame/variations structural pairing; the `K`-constancy check | merges | `UT3Tangent.validate` | checks: stack-free widths equal `frame.coordinate_shapes`; `C` is a suffix of the coordinate stack; nothing about masks (none to compare) | UM:142; `ufv_operations.py:766` (docstring) |

### 1.4 Module functions of UFV

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `__all__` UFV:36 | exports | inside | drop `UT3Variations`; `UT3FrameWeights`, `ufv_absorb_weights`, `check_ufw_pair` move; add `UT3BasePoint` | | |
| `ut3_orthogonal_representations` UFV:1100 | point → frame + centers (as `UT3Variations`) | signature | `ut3_orthogonal_representations(x: UniformTuckerTensorTrain, already_left_orthogonal: bool = False) -> UT3BasePoint` | `squash_tails=` removed (SPEC §4); wraps `(frame, centers)`; docstring's `L0..L2`, `R1..R3` already shows `d − 1` per store (`R1` is `R[0]`) | lib: `fitting.py:1199`; backend geometry uses the backend twin |
| `ut3svd_orthogonal_representations` UFV:1449 | T3-SVD gauge frame + centers + singular values | signature | `-> Tuple[UT3BasePoint, UT3Weights]` | | `ut3_svd.py:250` (docstring) |
| `_frame_of` UFV:1570 | re-wrap frame `.data` | same | | duplicate of UM:73 (merge them) | UFV:272, 1713; UM:181 |
| `_old_frame_data` UFV:1578 | old point's frame, minimal, orthogonalized | inside | returns `(frame_data, centers)` | today drops the centers (`[0]`, UFV:1600); `tt[1:-1]` at UFV:1589 is the *point's* ranks (unchanged) | UFV:270, 1693 |
| `ufv_aligned_padded_frame` UFV:1603 | aligned padded frame, compacted | signature | `-> Tuple[UT3BasePoint, NDArray]` | centers by `_ufv_padded_centers`, which lives in `backend/optimization/geometry.py:743` (move to algebra) | lib: backend geometry calls the backend twin |
| `UT3FrameWeights` UFV:1197-1440 (all 30 members), `_frame_weights_from_data` 1443, `check_ufw_pair` 1466, `ufv_absorb_weights` 1517 | experimental tangent metric | moves (SPEC §9: experimental folder) | | `masks` field is a `UT3VariationsMasks` (1241, 1446, pytree 1560-1564): needs its own holder once that class leaves (G12); `check_ufw_pair` 1499-1500 and `from_ut3weights` (`tt[:-1]`, `tt[1:]`, doc 1361) are index hazards | UM:323-362 |
| pytree `UT3Frame` UFV:1542 | children 4 supercores, aux `(shape, masks)` | same | | | |
| pytree `UT3Variations` UFV:1553 | children 2, aux `(shape, UT3VariationsMasks)` | leaves | | | |
| pytree `UT3FrameWeights` UFV:1560 | | moves | | | |

### 1.5 `UT3Tangent` (UM:91-857)

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `UT3Tangent` UM:92, fields `frame`, `variations` UM:126-127 | a vector | inside | `UT3Tangent(frame: UT3Frame, coordinates: Tuple[NDArray, NDArray])`; `V_sc: (d,)+K+C+(nU, N)`, `H_sc: (d,)+K+C+(rL, nD, rR)` | coordinates bare | lib: fitting, shared_geometry |
| `__post_init__`, `validate` UM:129-142 | structural checks | inside | | replaces `check_ufv_pair`: coordinate widths = `frame.coordinate_shapes`; frame `C` is a suffix of the coordinate stack | |
| `align_padded` UM:144 | one alignment step | inside | `align_padded(split, tucker_ranks=None, tt_ranks=None, sharing=None, update=…) -> (UT3Frame, NDArray)` | passes `(frame.data, coordinates)`; `tt_ranks=None` "the frame's own" needs `pad1(left)` in the backend | tests |
| `__repr__` UM:183 | | inside | | prints `tt_ranks={frame.left_ranks}`: becomes `d − 1` internal ranks under a label that says TT ranks | |
| `d`, `shape` UM:190-195 | | same | | | |
| `frame_stack_shape` UM:198 | `C` | same | | | |
| `tangent_stack_shape` UM:203 | `K` = coordinate stack minus `C` | inside | | reads `V_sc.shape[1:-2]` instead of `variations.stack_shape` | |
| `stack_shape` UM:213 | `K + C` | leaves (SPEC §3.3, ambiguous word) | `t.tangent_stack_shape + t.frame_stack_shape` | | UM:249, 313, 351, 362, 368; internal |
| `structure` UM:218 | frame's structure | leaves (one-liner) | `t.frame.structure` | | |
| `data` UM:225 | `(frame, variations)` objects | inside | `(frame.data, (V_sc, H_sc))` | arrays, not objects (SPEC §2 rule) | |
| `to_jax`, `to_numpy`, `copy`, `contains_jax` UM:228-243 | housekeeping | inside | | on bare coordinates | |
| `_check_same_tangent_space` UM:246 | same frame (structural + numerical) | renamed/inside | `_check_same_frame(other)` | structural: compare `frame.masks` (value), `shape`, coordinate stacks; numerical: masked `frames_equal_or_skip` as today. Today the structural part compares variation masks (G15) | UM:274, 280, 311, 359; `inner` |
| `__add__`, `__sub__` UM:271-281 | | inside | | no `_record_sum_gauge_scale` (SPEC §9) | |
| `corewise_equal` UM:284 | bitwise | leaves (bitwise) | | | |
| `__mul__`, `__rmul__`, `__neg__` UM:293-301 | | inside | | no `_record_scaled_gauge_scale` | |
| `__truediv__` | | new | `t / s` | ragged has it (manifold.py:447) | |
| `corewise_inner` UM:303 | masked coordinate dot, `K+C` | renamed | `coordinate_dot(other) -> NDArray  # shape=K+C` | backend `utv_corewise_inner` takes `(frame masks, a, b)` instead of two 4-tuples | lib: `fitting.py:811-844, 961` |
| `corewise_norm` UM:315 | | renamed | `coordinate_norm() -> NDArray  # shape=K+C` | | |
| `absorb_weights`, `weighted_norm`, `weighted_inner` UM:323-362 | experimental | moves (SPEC §9) | | | |
| `normalized` UM:364 | `v / v.corewise_norm()` per stack | leaves (SPEC §9, one-liner) | `v / v.coordinate_norm()` needs the norm broadcast to `(d,)+K+C+…`; with `__truediv__` by a stack-shaped array it is a one-liner only if `/` broadcasts over the stack | | tests |
| `allclose` UM:378 | today: coordinate distance | inside | compares vectors: gauges both, then the masked coordinate norm of the difference (SPEC §3.3, D) | | tests |
| `minimal_ranks`, `has_minimal_ranks`, `has_numerically_minimal_ranks`, `is_orthogonal` UM:402-449 | delegations | leaves (SPEC §9) | `v.frame.…` | | tests |
| `tangent_space_dimension` UM:408 | per-`C` dim, host loop | leaves per SPEC §9, **not a one-liner** (G6) | `v.frame.tangent_space_dimension` (if kept there) | uses `left_ranks` (`d+1`) as `tt_ranks` (UM:417, 423): needs `pad1` | tests |
| `_gauge_scale` UM:452 | recorded operand scale | leaves (SPEC §9) | | | |
| `gauge_residual` UM:460 | gauge defect relative to recorded scale | inside | `gauge_residual() -> NDArray  # shape=K+C` | `scale=` dropped; `utv_gauge_residual(frame, coordinates)` | lib: `fitting.py:801-824` |
| `is_gauged` UM:474 | predicate | same | | | |
| `gauged` | today `UNIFORM_MANIFOLD.project_oblique` | new | `UT3Tangent.gauged() -> UT3Tangent` | `utv_oblique_gauge_projection`; orth check in safe mode | |
| `to_ut3` UM:484 | doubled-rank UT3, `include_shift` | signature | `to_ut3() -> UniformTuckerTensorTrain` | `include_shift` removed (SPEC §9); shift is `(b.as_tangent() + v).to_ut3()` | `transport` UM:1138; `shared_geometry.py:384` |
| `to_dense` UM:498 | | signature | `to_dense() -> NDArray  # shape=K+C+shape` | | |
| `to_t3tangent` UM:508 | uniform → ragged | inside | | ragged `T3Tangent(frame, coordinates)`; coordinates unpacked with BL/BR (boundary legs sliced to 1) | tests |
| `from_t3tangent` UM:521 | ragged → uniform | inside | | `rL = max(b.left_ranks)` (UM:542) on a ragged frame whose `left_ranks` is `d − 1` long: empty at `d = 1`, and ignores the boundary width 1 → `max((1,) + …)` | tests |
| `reverse` UM:548 | | inside | | frame reverse + coordinate reverse on bare arrays | |
| `probe`, `apply`, `entries` UM:557-642 | `J v` | inside | | pass `(frame.data, coordinates)`; `PackedVectors` stays (§6) | tests |
| `probe_transpose`, `apply_transpose`, `entries_transpose` UM:644-732 | `Jᵀ c` at a frame, today a `UT3Tangent` | moves | `UT3Frame.*_transpose(…) -> UT3Cotangent` | backend returns bare `(V̂, Ĥ)`; `_remasked_transpose_output` (`utv_sampling.py:101`) no longer attaches masks (re-masking optional: padding don't-care) | lib: none (the frontend `LocalModel` uses the backend engine) |
| `sum_tangents` UM:734 | sum over `K` | inside | | `utv_sum_tangent_stack` on bare arrays: no mask OR | |
| `zeros` UM:746 | zero tangent, masks K-broadcast | inside | `zeros(frame, K=()) -> UT3Tangent` | no masks to build | UM:782; doctests |
| `unit` UM:764 | unit coordinate | inside | | no masks | |
| `zeros_like` UM:780 | | leaves (SPEC §9, `*_like`) | `UT3Tangent.zeros(v.frame, v.tangent_stack_shape)` | | |
| `from_vector`, `to_vector`, `save`, `load` | | undecided (G7) | | not on `UT3Tangent` today ("deliberate", UFV:9) | |
| `unstack_tangents` UM:785 | `K` → tree | inside | | `utv_unstack_tangent_stack` on bare arrays | UM:517 |
| `unstack_frame` UM:798 | `C` → tree | inside | | frames unstack with `(d, d, d−1, d−1)` leaf structure | UM:517 |
| `stack_tangents` UM:814 | tree → `K` | inside | | drop `_record_stacked_gauge_scale` | |
| `stack_frame` UM:836 | tree → `C`, ranks may vary along `C` | inside | | coordinates stack as plain arrays; masks come with the stacked frame | |
| pytree `UT3Tangent` UM:870 | children `(frame, variations)`, aux `None` | inside | children `(frame, V_sc, H_sc)`, aux `None` | compile key §2.2 | |

### 1.6 UM module helpers

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `__all__` UM:44 | | inside | drop `UniformManifoldGeometry`, `UniformCorewiseGeometry`, `UNIFORM_*`; add `UT3Cotangent`, `UT3CorewiseTangent`, `UT3CorewiseCotangent` (module undecided) | | |
| `_broadcast_variation_masks_over_K` UM:53 | `K`-fold mask copy | leaves (no masks on coordinates) | `ufv_masking._masks_over_stack` where an array op needs it | | UM:757, 917; `fitting.py:728` |
| `_ut3frame_from_data` UM:73 | re-wrap | merges | `ubv._frame_of` (identical) | | UM:810, 856 |
| `_ut3variations_from_data` UM:77 | re-wrap | leaves | | | UM:693-742, 1027-1125; `shared_geometry.py:235-354` |
| `_flatten_tangents` UM:81 | tree flatten | same | (duplicate of `manifold.py:1476`; one copy serves both) | | UM:822, 844 |
| `_ut3_from_data` UM:884 | re-wrap a UT3 | same | | | UM:1099, 1245; `fitting.py:1046` |
| `_require_orthogonal_frame` UM:888 | safe-mode ORTH | merges | `manifold._require_orthogonal_frame` for both layers | the uniform one feeds `frame.data[:4]` (supercores only) to `checks_active`/`effective_rtol`; the ragged one feeds `frame.data` | UM: 5 sites; `shared_geometry.py:237-355` |
| `_randn_variations_at` UM:907 | raw Gaussian coordinates, masks K-broadcast | inside | bare randn of `frame.coordinate_shapes` over `K + C` | | UM:988, 1193 |
| `_keep_raw_padding` UM:923 | serves `zero_padding=False` | undecided (§4) | | masks from the frame's slot masks | UM:989; `shared_geometry.py:274` |
| `UNIFORM_MANIFOLD`, `UNIFORM_COREWISE` UM:1248-1249 | singletons | leaves (SPEC §9) | `MANIFOLD`, `COREWISE` | | lib: `__init__`, `optimizers.py` (docs), `fitting.py:989-1010, 1188`, `shared_geometry.py` (≈20), `geometry.py` docstrings |

### 1.7 The geometries: each uniform method against the one geometry

"Differs from ragged" lists every difference beyond which backend function is called.

| today (uniform) | one geometry, handed uniform objects | differs from its ragged twin today in |
|---|---|---|
| `UniformManifoldGeometry.frame(x)` UM:967 → `UT3Frame` | `MANIFOLD.base_point(x: UniformTuckerTensorTrain) -> UT3BasePoint` (= `ut3_orthogonal_representations(x)`) | nothing |
| `.randn(frame, stack_shape, zero_padding=True)` UM:974 | `MANIFOLD.randn(frame: UT3Frame, K=()) -> UT3Tangent`: raw coordinates, then the orthogonal gauge projection | the `zero_padding` argument and the `_keep_raw_padding` path (§4); the masks are built for the raw draw |
| `.random_orthogonal(...)` UM:991 | leaves (SPEC §9) | `tt_ranks` may be a `(d+1,)+C` array (varying ranks) |
| `.randn_like(t, zero_padding)` UM:1005 | leaves (SPEC §9): `MANIFOLD.randn(t.frame, t.tangent_stack_shape)` | `zero_padding` |
| `.project(v)` UM:1014 | `MANIFOLD.riesz(g: UT3Cotangent) -> UT3Tangent` (`utv_orthogonal_gauge_projection`) | ORTH check on `frame.data[:4]` |
| `.project_oblique(v)` UM:1029 | `UT3Tangent.gauged()` | as above |
| `.inner(t1, t2)` UM:1044 | `MANIFOLD.inner(u, v)`: same frame, then `u.gauged().coordinate_dot(v.gauged())` | the dot is **masked** (`utv_corewise_inner` zeroes padding first; ragged uses `cw.corewise_stack_dot` on raw cores). This masking is needed because padding is don't-care, and stays. Safe-mode checks on `[:4]`/`[:2]` slices |
| `.norm(t)` UM:1070 | `MANIFOLD.norm(v)` | as `inner` |
| `.retract(p)` UM:1088 | `MANIFOLD.retract(b: UT3BasePoint, v: UT3Tangent) -> UniformTuckerTensorTrain` (`utv_retract(frame, centers, coordinates)`) | the output masks are built from the frame's masks (`left` with the boundaries), so the result's rank structure is the frame's |
| `.project_ambient(frame, grad)` UM:1101 | `MANIFOLD.project_ambient(frame: UT3Frame, z: UniformTuckerTensorTrain) -> UT3Tangent` | **no dense path and no `method=`**: a dense `grad` raises `TypeError` (UM:1117-1122). One method serving both layers has an argument (`method`) meaningful on one layer only (G10) |
| `.transport(v, new_frame)` UM:1127 | `MANIFOLD.transport(v, frame)` = `project_ambient(frame, v.to_ut3())` | none |
| `UniformCorewiseGeometry.frame(x)` UM:1169 → `(B, G, G, G)` frame with masks `(tucker, tucker, tt, tt)`, `d + 1` | `COREWISE.base_point(x) -> x` | the corewise frame goes (SPEC §3.6) |
| `.randn(frame, K, zero_padding)` UM:1183 | `COREWISE.randn(x: UniformTuckerTensorTrain, K=()) -> UT3CorewiseTangent` | `zero_padding`; today zero padding is produced by `project` (masking), ragged has none |
| `.randn_like` UM:1196 | leaves | |
| `.project(v)` UM:1205 | `COREWISE.riesz(g: UT3CorewiseCotangent) -> UT3CorewiseTangent`: identity | **today it is not the identity**: it zeroes the padding (UM:1212-1214), ragged returns `v`. Under the design it is the identity on the arrays (padding don't-care) |
| `.inner`, `.norm` UM:1216-1234 | `COREWISE.inner(u, v)`: masked coordinate dot of core-shaped supercores | masked by the **point's** masks (`UT3Masks`), which the corewise classes must carry (G2) |
| `.retract(p)` UM:1236 | `COREWISE.retract(x, v) -> x + v` (`utv_corewise_retract(x.data, v)`) | today reads `(B, G)` out of the frame (`frame_data[0]`, `[2]`, `utv_operations.py:397-398`), no frame-kind guess (the ragged one guesses) |

### 1.8 The new classes

None exists today. Each is a frozen dataclass and a pytree; masks are host numpy and ride as value-hashed aux only on
`UT3Frame` (and the corewise classes, G2).

**`UT3BasePoint`** (SPEC §3.2)

| member | type / layout |
|---|---|
| `frame` | `UT3Frame` |
| `tucker_centers` | `NDArray  # (d,)+C+(nU, N)`, real entries `up[i] ⊗ shape[i]` |
| `tt_centers` | `NDArray  # (d,)+C+(rL, nD, rR)`, real entries `BL[i] ⊗ down[i] ⊗ BR[i]` |
| `centers` | `(tucker_centers, tt_centers)` |
| `data` | `(frame.data, (Vc_sc, Hc_sc))` = `((D_sc, U_sc, L_sc, R_sc, shape, (down, up, left, right)), (Vc_sc, Hc_sc))` |
| `d`, `shape`, `stack_shape` (`C`, exact: centers carry no `K`) | from the frame |
| `to_jax`, `to_numpy`, `copy`, `contains_jax`, `__repr__`, `validate`, `save`, `load` | housekeeping; `validate` requires the centers' shapes `(d,)+C+frame.coordinate_shapes` |
| `to_ut3() -> UniformTuckerTensorTrain` | Tucker `D_sc`; TT `L_sc` then `Hc_sc[d−1]` re-padded `rR → rL` on its right leg; masks `(down, (e0,)+left+(e0,))` |
| `as_tangent() -> UT3Tangent` | zeros except `Hc[d−1]` in slot `d−1` |
| `consistency_residual`, `is_consistent(rtol)` | backend `ufv_centers_consistency_residual` |
| `stack`, `unstack`, `reverse`, `allclose` | `C` stack; reverse needs the centers reversed too |
| `padded(…)` (static) | see G11 |
| pytree | children `(frame, Vc_sc, Hc_sc)`, aux `None` |
| cross-layer `from_t3basepoint`, `to_t3basepoint` | undecided (G20) |

**`UT3Tangent`** (1.5): `data = (frame.data, (V_sc, H_sc))`; `V_sc: (d,)+K+C+(nU, N)`, `H_sc: (d,)+K+C+(rL, nD, rR)`;
masks are the frame's slot masks broadcast over `K`; `shape` the frame's.

**`UT3Cotangent`** (SPEC §3.4)

| member | type / layout |
|---|---|
| `frame`, `coordinates`, `tucker_coordinates`, `tt_coordinates`, `d`, `shape`, `frame_stack_shape`, `tangent_stack_shape`, `data` | as `UT3Tangent` |
| `+`, `−`, scalar `*`, `/`, unary `−` | same frame (structural mask compare + numerical, G15) |
| `pair(v: UT3Tangent) -> NDArray  # shape=K+C` | masked coordinate dot; same frame |
| `allclose(other)` | masked coordinates |
| `zeros(frame, K)`, `stack_tangents`/`unstack_tangents`, `stack_frame`/`unstack_frame`, `reverse` | as the tangent |
| `from_vector`, `to_vector`, `save`, `load` | undecided for the uniform layer (G7) |
| pytree | children `(frame, V_sc, H_sc)`, aux `None` |

**`UT3CorewiseTangent`, `UT3CorewiseCotangent`** (SPEC §3.6)

| member | type / layout |
|---|---|
| fields | `tucker_supercore: (d,)+K+C+(n, N)`, `tt_supercore: (d,)+K+C+(r, n, r)`, `shape: Tuple[int, ...]`, `masks: UT3Masks` with stack `C` (the point's `tucker_edge_mask (d,)+C+(n,)`, `tt_edge_mask (d+1,)+C+(r,)`, boundary tails allowed) |
| `data` | `(dB_sc, dG_sc, shape, masks.data)`, mirroring `UniformTuckerTensorTrain.data` (G2) |
| `+`, `−`, `*`, `/` | structural check only: same `shape`, same masks, same stacks (vectors at different points combine) |
| `coordinate_dot`, `coordinate_norm` (tangent); `pair` (cotangent) | masked by `masks` |
| `allclose`, `zeros(x, K)`, `to_vector`/`from_vector` (undecided, G7), stacking along `K` | |
| `K` | the leading axes of the supercores beyond the masks' `C` |
| pytree | children `(dB_sc, dG_sc)`, aux `(shape, UT3Masks)` |

---

## 2. Gaps and conflicts

### G1. "The frontend calls the backend geometry for the layer of its data" meets a stateful uniform backend geometry

Where: SPEC §3.5/§4 ("Each frontend method unpacks its arguments, calls the backend geometry for the layer of its data,
and wraps the result") and §6 ("The uniform backend geometries keep their mask fields").

Problem: `UniformManifoldGeometryOps` is not a stateless operator set; it is built per rank structure
(`from_point`, which refuses a non-minimal point, `geometry.py:801-832`; or `from_frame(frame_data, plain_masks)`,
835-852) and holds `shape`, the point's `masks`, and `var_masks`. A frontend `MANIFOLD.riesz(g)` on a `UT3Cotangent`
would have to build one per call, and `from_frame` needs the **point's** plain masks, which a `UT3Frame` does not carry
and which differ from the frame's at TT slack (`geometry.py:678-684`, `_uniform_point` docstring). Today the uniform
frontend calls the algebra (`utv_*`) directly (R11 §6.3), so this did not arise.

Options: (a) the frontend calls the algebra functions directly for the uniform layer, as today (no parallel
implementation, just no geometry object in between); (b) build a backend geometry per call with `from_frame` and plain
masks derived as `(down, (e0,)+left+(e0,))`: correct for the methods that read only `var_masks`, wrong for anything that
reads the point's masks at slack; (c) let the uniform backend methods that take a frame read the masks from
`frame_data[5]`, and keep the fields only for the methods whose input is bare state (`base_point(x_sc)`, `retract`'s
output masks). (c) is the SPEC's own open question "whether they can lose them".
Recommendation: (a) for this change; record (c) for the compiled-loop check. The SPEC's sentence would then read
"calls the backend function for the layer of its data".

### G2. Corewise vectors on padded arrays need masks; the SPEC gives none

Where: SPEC §3.6 and §6 (`UT3CorewiseTangent`, `UT3CorewiseCotangent`, "no frame, no base point").

Problem: the coordinate dot and `+` of padded supercores need the masks (padding is don't-care, so an unmasked dot
sums junk; UM:1216-1234 today mask through the `(B,G,G,G)` frame's masks). With no frame there is nowhere else to get
them. The `K`/`C` split also needs something with stack `C`. And `.data` "the raw tuple" is ambiguous for uniform:
`(dB_sc, dG_sc)` alone is not usable without masks.

Options: (a) the corewise classes carry `(shape, UT3Masks)` as value-hashed aux, masks at stack `C`, like a
`UniformTuckerTensorTrain`; `.data = (dB_sc, dG_sc, shape, masks)`; (b) bare supercores, masks passed to every
operation from the point (but `coordinate_dot(u, v)` has no point).
Recommendation: (a). The masks are structure, not the point; vectors at different points of equal rank structure still
combine.

### G3. `UT3BasePoint.to_ut3` cannot concatenate `L_sc` and the last TT center as they stand

Where: SPEC §3.2 (`to_t3()`: TT cores `L` followed by the last TT center).

Problem: a `UniformTuckerTensorTrain` has one TT supercore `(d,)+C+(r, n, r)`. `L_sc` slices are `(rL, nD, rL)`,
`Hc_sc[d−1]` is `(rL, nD, rR)`. When `rR ≠ rL` the last slice must be re-padded on its right leg, which is the boundary
(`e0`): slice to width 1 and pad to `rL`. The TT mask is `(e0,) + left + (e0,)`, length `d + 1`. Today `to_ut3` used
the right store with `frame_right_mask` (UFV:402-404) and no re-padding. Also at `d = 1` the TT supercore is
`Hc_sc` alone, `(1,)+C+(rL, nD, rR)`, and needs both legs brought to a common width.
Recommendation: a backend function `ufv_point_from_centers(frame_data, centers) -> UT3 .data`, written once with the
`d = 1` case tested; the retraction (`utv_retract`) already builds a similar concatenation and should share it.

### G4. The boundary slot needs a padded width; `d = 1` makes it invisible

Where: SPEC §6 ("a boundary bond is a padded axis with exactly one real slot, the first").

Problem: `e0` needs `rL ≥ 1` and `rR ≥ 1`; today's `validate` does not check this, because the boundary masks were
stored. At `d = 1` the stores are empty, `rL`, `rR` come only from the trailing axes of empty arrays, and
`UT3Tangent.from_t3tangent` computes `rL = max(b.left_ranks)` (UM:542), which on a `d − 1 = 0`-long ragged
`left_ranks` raises. Recommendation: `UT3Frame.validate` requires `rL, rR ≥ 1`; the packers use
`max((1,) + ranks)`; a `d = 1` test for every uniform frame operation.

### G5. The frame's `down` mask serves two different slices of `L` and `R`

Where: `ufv_masking.ufv_apply_frame_masks` (`DM_t`, `ufv_masking.py:125, 129-130`), used by `UT3Frame.apply_masks`,
`corewise_equal`, `to_t3frame`, `UT3Tangent._check_same_tangent_space` (UM:264-265) and `stack_tangents` (UM:826).

Problem: not in the SPEC. Today slice `i` of both `L_sc` and `R_sc` sits at site `i`, so one `down` array masks both.
Under the design `L[e]` is at site `e` and `R[e]` at site `e + 1`: `L` takes `down[:-1]`, `R` takes `down[1:]`. The
same applies to every function that zips `R_sc` against `D_sc` or `down`. A silent wrong answer, since the shapes
agree. Recommendation: state it in SPEC §6 next to the coordinate masks, and test with Tucker ranks that differ
between neighbouring sites.

### G6. `tangent_space_dimension` and `minimal_ranks` are not one-liners on the uniform layer

Where: SPEC §9 (delegating one-liners on `T3Tangent` incl. `tangent_space_dimension`; `T3Frame.minimal_ranks`).

Problem: the uniform `tangent_space_dimension` (UM:408-431) is a host loop over `C` with per-element ranks; with
`left_ranks` of length `d − 1` it also has to put the two boundary 1s back before calling
`ranks.compute_manifold_dim`. `minimal_ranks` likewise needs the boundaries re-attached. A user's replacement is five
lines and has an off-by-one trap. Options: (a) keep `tangent_space_dimension` and `minimal_ranks` on the frame (a frame
determines its tangent space, so the frame is their natural home); (b) a `ranks` helper taking frame ranks.
Recommendation: (a) on both `T3Frame` and `UT3Frame`; the tangent's delegating copies go as the SPEC says.

### G7. Persistence and flattening of uniform coordinates

Where: SPEC §3.3/§3.4 list `save`, `load`, `to_vector`, `from_vector` "as today"; §6 says "the same nouns". Today
`UT3Tangent` has none of the four (UFV:9 calls the asymmetry deliberate), and the only way to save uniform coordinates
is `UT3Variations.save/load` (UFV:895-903), which leaves.

Problem: removing `UT3Variations` loses the ability to save uniform coordinates unless the tangent gains `save/load`.
`to_vector` on padded arrays needs a choice (real slots only, in which order; varying ranks along `C` give ragged
lengths), which is why it was left out. Options: (a) `UT3Tangent.save/load` and `UT3Cotangent.save/load` (frame plus
coordinates, as `UT3Frame.save` does), no vectors; (b) all four. Recommendation: (a); vectors stay out, as now.

### G8. A raw (ungauged) random tangent at a manifold frame loses its constructor

Where: today `UNIFORM_COREWISE.randn(UNIFORM_MANIFOLD.frame(x))` (doctests UM:580, 610, 637, 678) and
`UT3Variations.randn_like(frame)`. Under the design `COREWISE.randn` takes a point and returns a corewise vector;
`MANIFOLD.randn` is gauged. The capability remains by hand (randn arrays of `frame.coordinate_shapes`), and the
doctests can use `MANIFOLD.randn`. Noted so the doctests and tests that use it are found; no proposal.

### G9. `zero_padding=` and `apply_masks()`: recorded only

See §4.

### G10. `project_ambient` with one signature for two layers

`MANIFOLD.project_ambient(frame, z, method='contraction')`: `method` chooses the dense algorithm, ragged only; the
uniform layer refuses a dense `z` (UM:1117-1122). One method then has an argument meaningful on one layer. Options:
keep it and document "ragged, dense only"; or refuse `method` on uniform. A small thing; the maintainer's call.

### G11. Padded base points on the uniform layer have no centers function for block layout

Where: SPEC §7 (`T3Frame.padded` → `T3BasePoint.padded`; the aligned constructor returns a base point).

Problem: `UT3Frame.padded` returns **block layout** (gappy masks, UFV:247-250). The only uniform padded-centers function,
`_ufv_padded_centers` (`geometry.py:743-776`), assumes the **compacted** layout (it gathers real slots first) and lives
in `backend/optimization`, while the frontend function that needs it (`ufv_aligned_padded_frame`) and the block-layout
`padded` belong with the algebra. `_old_frame_data` (UFV:1600) discards the old centers today. Also: `UT3Tangent.align_padded`
returns only a new frame; the zero-padded centers stay valid only if alignment leaves the old blocks bitwise, which I did
not verify. Recommendation: move `_ufv_padded_centers` to `backend/algebra/uniform_padded_frames.py`; add the block-layout
case (old centers in the old blocks, zeros in the new); return centers from `_old_frame_data`.

### G12. `UT3FrameWeights` is built on `UT3VariationsMasks`

The experimental weights' `masks` field (UFV:1241), their pytree aux (1560-1564) and `_frame_weights_from_data` (1446)
use `UT3VariationsMasks`. When that class leaves, the experimental folder needs its own value-hashed holder, or the
weights take their masks from the frame they pair with (`check_ufw_pair` already demands they equal the frame's). Not
blocking; it must be in the experimental item's scope.

### G13. What the compile key of a `UT3Tangent` is, today and after

Today (run): the treedef is `UT3Tangent[aux None]( UT3Frame[aux (shape, UT3FrameMasks)](4 leaves),
UT3Variations[aux (shape, UT3VariationsMasks)](2 leaves) )`, plus the 6 leaf avals. `UT3FrameMasks` hashes by value
four arrays `(d,)+C+(·)` and `(d+1,)+C+(·)`; `UT3VariationsMasks` hashes four arrays of `(d,)+K+C+(·)`, materialized
`K`-fold (UFV:559-565; run: `(3, 3, 2)` for `K = (3,)`).

After: `UT3Tangent[aux None]( UT3Frame[aux (shape, UT3FrameMasks)](4 leaves), V_sc, H_sc )`, with `UT3FrameMasks` of
`(d,)` and `(d−1,)` arrays. Nothing is lost from the key: the variation masks were a function of the frame masks and
`K` (`check_ufv_pair` enforced it), and `K` is in the leaf avals. The `K`-fold hash goes.

Is anything that was static now recomputed in a traced function? No. The slot masks are derived on the host from the
frame's aux (`ufv_variation_masks`, numpy), at trace time only; they are not part of the compiled program. In eager
use they are recomputed per call (cheap); a cached property on `UT3Frame` would hold them, and is empty after a pytree
round trip, which is harmless. The backend functions that today receive `K + C` masks inside variation `.data`
(`utv_corewise_inner`, `utv_gauge_residual`, `utv_orthogonal_gauge_projection`, `utv_sum_tangent_stack`, ...) must
receive the frame's masks and broadcast over `K` themselves (`ufv_masking._masks_over_stack` already does this, and the
backend geometry already works this way with `_var_masks_for`, `geometry.py:665-675`).

### G14. `K`-constancy and varying `C` ranks: who enforces what

Today: `check_ufv_pair` (UFV:1083-1097, run in `UT3Tangent.validate` on every construction and pytree unflatten)
enforces that the variation masks equal the frame's shifted masks broadcast over `K`, so constant along `K`;
`UT3Variations._check_same_tangent_structure` and `UT3Tangent._check_same_tangent_space` (UM:254) compare them;
`sum_stack`/`utv_sum_tangent_stack` OR them, which would hide a `K`-variation.
After: coordinates carry no masks, and the frame's masks have stack `C` only, so "constant along `K`" is true by
construction and needs no check. Varying ranks along `C` are carried by the frame masks as today. What `validate` must
still check: the frame's `C` is a suffix of the coordinate stack, and the coordinate widths match the frame's.

### G15. "Same frame" must keep a structural part that survives `jit`

Where: SPEC §6 ("the same-mask precondition becomes same frame") and §2 ("identity as the fast path").

Problem: under a trace the numerical frame comparison skips (`safety.frames_equal_or_skip`), so today the only guard
under `jit` is the structural comparison of variation masks and stacks (UM:249-257). If "same frame" is read as the
numerical check only, a traced `u + v` of tangents at frames of different rank structure (same padded widths) passes
silently. Recommendation: `_check_same_frame` compares `frame.masks` (value), `frame.shape` and the coordinate stacks in
every mode, then the numerical check where active; the cotangent's `pair` and arithmetic likewise.

### G16. Other decisions the SPEC leaves open for this area

| Question | Recommendation |
|---|---|
| The uniform names: `uniform_variation_shapes`, the mask field names `frame_left_mask`/`frame_right_mask` | `coordinate_shapes`; field names to the rename slice |
| Which module holds `UT3BasePoint`, `UT3Cotangent`, the uniform corewise classes | beside their ragged twins' module choice (M1's lane) |
| Cross-layer converters for `UT3BasePoint`, `UT3Cotangent` (today the centers convert through `UT3Variations.from_t3variations`) (G20) | mirror `UT3Tangent.from_t3tangent` / `to_t3tangent` on both; leaving them out loses the conversion |
| `UT3Frame.data_size` (SPEC §3.1 lists `data_size` for the frame) | add if `T3Frame` keeps it |
| The two identical re-wrap helpers `UFV._frame_of` and `UM._ut3frame_from_data` | merge |

---

## 3. Indexing hazards

Every place in the two files that indexes, slices, zips or sizes a left or right store or its masks.

| # | `file:line` | today | under the design |
|---|---|---|---|
| 1 | UFV:62-63 | mask comments `(d+1,)` | `(d−1,)` |
| 2 | UFV:94-100 | doctest: `left`, `right` supercores `(d, …)`, masks `(d+1, r)` with boundary rows | `(d−1, …)`, masks `(d−1, r)` of internal bonds only |
| 3 | UFV:112-113 | field comments `(d,)` | `(d−1,)` |
| 4 | UFV:149-154 | `rL = L_sc.shape[-1]`, `rR = R_sc.shape[-1]` | same expression; at `d = 1` the leading axis is 0; require ≥ 1 |
| 5 | UFV:192-197 | `left_ranks`, `right_ranks`: `d + 1` bonds `0…d` | `d − 1` internal bonds; `left_ranks[e]` is bond `e + 1` |
| 6 | UFV:284 | `left_ranks` passed as `tt_ranks` (`d + 1`) to `compute_minimal_ranks` | `(1,) + left + (1,)` |
| 7 | UFV:291-295 | `left == right` over `d + 1`; `left == mn_tt` (`d + 1`) | over `d − 1`; `left == mn_tt[1:-1]` |
| 8 | UFV:388 | `to_t3frame` leaf structure `((None,)*d,)*4` | `(d, d, d−1, d−1)` |
| 9 | UFV:402-404 | `to_ut3`: TT supercore = `R_sc` (`d` slices), TT mask = `frame_right_mask` (`d + 1`) | moves to `UT3BasePoint.to_ut3`: `L_sc` (`d − 1`) + `Hc_sc[d−1]`, mask `(e0,)+left+(e0,)` (G3) |
| 10 | UFV:441 | `random_orthogonal_like` passes `left_ranks` as `tt_ranks` | leaves; the documented replacement uses `(1,)+left+(1,)` |
| 11 | UFV:498-499, 503-504, 513-518 | `validate`: `L_sc`, `R_sc` `(d,)…`, masks `(d+1,)…` | `(d−1,)…` for all four |
| 12 | UFV:533-535 | `unstack`: `ufv_leaf_structure(self.d, 4)` (four stores of `d`) | `(d, d, d−1, d−1)` |
| 13 | UFV:994 | `_variation_masks_of`: `frame_left_mask[:-1]`, `frame_right_mask[1:]` | `(e0,)+left`, `right+(e0,)` (BL, BR) |
| 14 | UFV:1043-1044, 1049, 1059 | `check_ufv_pair` doctest: frame masks `(d+1, r)`, variation masks `bl[:-1]`, `br[1:]` | goes with the function |
| 15 | UFV:1090-1091 | `check_ufv_pair`: `frame_left_mask[:-1]`, `frame_right_mask[1:]` | goes; no mask compare |
| 16 | UFV:1133-1137 | docstring: `left = (L0, L1, L2)`, `right = (R1, R2, R3)` | already `d − 1` each; the code index of `R1` is `R[0]`: say so in the docstring |
| 17 | UFV:1239-1240, 1293-1298 | `UT3FrameWeights` left/right weights `(d,)+C+(r,)` per `H` slot | moves; its left/right weights cover BL/BR legs, including the boundary slot |
| 18 | UFV:1361-1364 | `from_ut3weights` doc: `left = tt[:-1]`, `right = tt[1:]` (backend `ufv_operations.py:812-813`) | moves; same slicing of the point's `d + 1` TT weights (the point's ranks, unchanged) |
| 19 | UFV:1499-1500 | `check_ufw_pair`: `frame_left_mask[:-1]`, `frame_right_mask[1:]` | moves; becomes BL, BR |
| 20 | UFV:236, UM:149, UFV:1606 | `tt_ranks` argument `len=d+1` (target point ranks) | unchanged (the point's ranks); but "`None` = the frame's own" (UM:149) must re-attach the boundaries |
| 21 | UFV:1589 | `_old_frame_data`: `tt[1:-1]` on the point's TT ranks | unchanged (the point's) |
| 22 | UM:185 | `__repr__` prints `frame.left_ranks` as `tt_ranks` | `d − 1` internal ranks: relabel or pad |
| 23 | UM:416-424 | `tangent_space_dimension`: `left` `(d+1,)+C` used as `tt_ranks` | `(1,)+left+(1,)` per element (G6) |
| 24 | UM:542-543 | `from_t3tangent`: `rL = max(b.left_ranks)`, `rR = max(b.right_ranks)` | `max((1,) + …)`; at `d = 1` the ragged lists are empty |
| 25 | UM:806-807 | `unstack_frame` leaf structure `ufv_leaf_structure(self.d, 4)` | `(d, d, d−1, d−1)` |
| 26 | UM:1176-1178 | corewise frame doc: `left = right = tt_edge_mask`, full `d + 1` | goes with the corewise frame |
| 27 | UM:264-265, 826 (through `ufv_apply_frame_masks`) | one `down` mask over slice `i` of both `L_sc` and `R_sc` | `L_sc` with `down[:-1]`, `R_sc` with `down[1:]` (G5) |
| 28 | UFV:217, 377, 384 (through `ufv_apply_frame_masks`) | same as 27 | same |
| 29 | UFV:415 (`ufv_frame_reverse`) | new `L[i]` from old `R[d−1−i]` over `d` | new `L[e]` from old `R[d−2−e]` over `d − 1` |

29 sites in the two files (8 of them reach the backend through `ufv_apply_frame_masks`, `ufv_frame_reverse`,
`ufv_leaf_structure`, `ufv_variation_masks`).

---

## 4. `zero_padding=` and `apply_masks()` (recorded; nothing proposed)

Both concern the contents of padding, which the maintainer has declared don't-care. The SPEC does not mention them.

| Member | What it does | Library callers | Test callers |
|---|---|---|---|
| `UT3Frame.apply_masks()` UFV:214 | zero the frame's padding | `to_t3frame` UFV:384 | `test_uniform_frame_variations_format.py` (≈12), `backend/test_geometry.py:465, 528`, `oracle_sweeps/o1_uniform.py:131-234`, `test_uniform_manifold.py:94` |
| `UT3Variations.apply_masks()` UFV:737 | zero the coordinates' padding | `to_t3variations` UFV:767 | as above |
| `zero_padding=` on `UNIFORM_MANIFOLD.randn` UM:978, `.randn_like` UM:1008, `UNIFORM_COREWISE.randn` UM:1187, `.randn_like` UM:1199, `UT3Variations.randn` UFV:955, `.randn_like` UFV:1007, `_filled` UFV:914 | `True` (default): padding zero; `False`: the raw N(0,1) draw stays in the padding (`_keep_raw_padding` UM:923 puts it back after the projection) | `shared_geometry.py:268-279` (`SharedGeometry.randn`, `randn_like`) | `test_uniform_frame_variations_format.py:743-760`, `backend/test_uniform_fitting.py:70-71`, `test_fitting.py:584, 1077` |

Under the design, `UT3Variations.apply_masks` and its `zero_padding` go with the class. The two that remain open are
`UT3Frame.apply_masks` and `zero_padding` on `randn`; once one `MANIFOLD.randn` serves both layers, `zero_padding` would
be an argument with meaning on one layer only. Also: `UNIFORM_COREWISE.project` zeroes padding today, so it is not the
identity its ragged twin is (1.7).

## 5. `PackedVectors` (left as it is)

Appears in `UT3Tangent.probe` (UM:559, return 562), `apply` (UM:595), `probe_transpose` (UM:647 `ww`, 649 `c`),
`apply_transpose` (UM:698 `ww`), through `ut3._require_packed` (UM:589, 616, 690-691, 711). Under the design the
transposes move to `UT3Frame` with the same `PackedVectors` arguments.

## 6. Backend functions this area depends on whose signatures change (for the backend lanes)

Each takes a uniform variations `.data` 4-tuple `(V, H, shape, masks)` today and would take `(frame_data, (V, H))` or
the frame's masks: `utv_corewise_inner` (`utv_operations.py:420`), `utv_sum_tangent_stack` (160),
`utv_stack_tangent_stack` / `utv_unstack_tangent_stack` / `utv_stack_frame_stack` / `utv_unstack_frame_stack`
(103-158), `utv_to_ut3` (188), `utv_retract` (333; plus centers), `utv_corewise_retract` (380; takes the point),
`utv_orthogonal_gauge_projection` (449), `utv_oblique_gauge_projection` (500), `utv_gauge_residual` (537; `scale=`
goes), `utv_project_ut3_onto_tangent_space` (580; returns bare), the three `utv_*_transpose` in `utv_sampling.py`
(114-170; `_gauge_masks_over_Knew`, `_remasked_transpose_output` drop the masks), `ufv_variations_reverse`,
`ufv_stack`/`ufv_unstack`/`ufv_leaf_structure` (per-store lengths), `ufv_conversions.t3variations_to_ut3variations` /
`ut3variations_to_t3variations` (return bare), `ufv_masking.ufv_apply_variations_masks` (masks with stack `C`,
broadcast over `K`), `ufv_masking.ufv_apply_frame_masks` (BL/BR, `down[:-1]`/`down[1:]`), `ufv_masking.ufv_variation_masks`
(BL/BR), `ufv_variation_masks_over_stack` (unchanged use). `utv_align_padded_frame` takes `(frame_data, coordinates)`.

## 7. Size

| Part | Lines today | Change |
|---|---|---|
| `UT3VariationsMasks`, `UT3Variations`, `check_ufv_pair` (UFV:546-1098) | ≈ 550 | deleted; ≈ 40 lines of their logic reappear in `UT3Tangent` (validate, structural check, `unit`) |
| `UT3FrameWeights` and its functions (UFV:1197-1532, UM:323-362) | ≈ 380 | moved to the experimental folder; needs a mask holder (G12) |
| `UT3Frame` (UFV:79-543) | ≈ 465 | ≈ 60 changed (validate, ranks, minimal-rank checks, leaf structures, docstring); ≈ 70 leave (`to_ut3`, `to_dense`, `orthogonalize`, `consistency_*`, `from_ut3`, `random_orthogonal*`, `corewise_equal`, `has_numerically_minimal_ranks`); ≈ 30 new (transposes, `allclose` meaning) |
| `UT3BasePoint` | 0 | ≈ 200 new |
| constructors and aligned frames (UFV:1100-1190, 1449-1463, 1567-1713) | ≈ 260 | ≈ 40 changed (return types, centers, `squash_tails`) |
| `UT3Tangent` (UM:91-875) | ≈ 785 | ≈ 200 changed, mostly mechanical (bare coordinates, renames, no gauge scale); ≈ 150 leave; ≈ 90 move (transposes) |
| `UT3Cotangent`, `UT3CorewiseTangent`, `UT3CorewiseCotangent` | 0 | ≈ 350 new |
| uniform geometries and helpers (UM:877-1249) | ≈ 370 | deleted; ≈ 80–120 lines of uniform branches added to `MANIFOLD` / `COREWISE` |

Roughly 2,000 of the 2,962 lines are touched: ≈ 1,000 deleted or moved, ≈ 700 new, ≈ 300 changed.

Mechanical: mask comments and shape checks, leaf structures, removal of the variation-mask plumbing (`_variation_masks_of`,
`_broadcast_variation_masks_over_K`, re-wraps), the gauge-scale removal, renames, moving the transposes.

Needs thought: the boundary `e0` masks and `rL, rR ≥ 1` (G4); `R`'s mode mask `down[1:]` (G5); `to_ut3` assembly and
`d = 1` (G3); the minimal-rank and dimension helpers with boundaries re-attached (G6); the structural half of "same
frame" under `jit` (G15); the corewise classes' masks (G2); block-layout centers for padded base points (G11); how the
one geometry reaches the uniform backend (G1).
