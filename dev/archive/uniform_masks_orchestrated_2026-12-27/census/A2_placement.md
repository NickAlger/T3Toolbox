# Census A2: where each uniform method goes under STATEMENT.md

Branch graded-messages; read-only; nothing run. Method list and "today" classes from `A_frontend_methods.md`, with sources reopened where a row did not decide. `s.N` = sentence N of STATEMENT.md; "rule" = its derived-rules table. Tier "-" = plumbing or conversion. Where a tier is not in the CLAUDE.md table (rank arithmetic, augmentation = 3; weights = 0/1) it is my assignment.

Conventions: for base points, tangents and cotangents there is no masks class of their own; their mask half is `UT3FrameMasks`. For corewise vectors it is `UT3Masks`. `__rmul__` aliases are not counted (census does not). The field `shape` (not a method) goes to the masks. "compose" / "mask first" presumes a `masked` for that class; sentence 3 only defines it for a T3 (catch 1).


## UT3Masks

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| __post_init__ | MASKS | - | MASK | s.2 | also holds `shape` |
| data | MASKS | - | MASK | s.2; rule: shape is part of the masks | returns shape and the two edge masks |
| __hash__ | MASKS | - | MASK | s.2 | compare `shape` too; traced jax masks cannot be hashed |
| __eq__ | MASKS | - | MASK | s.2 | compare `shape` too; traced jax masks cannot be hashed |

## UniformTuckerTensorTrain

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| supercores | DATA | - | CHAIN | s.1 | nothing |
| data | SPLIT | - | BOTH | s.1, s.2 | chain.data = 2 arrays; masks.data = shape + 2 masks |
| d | DATA | - | BOTH | both halves have them | nothing |
| stack_shape | DATA | - | BOTH | both halves have them | nothing |
| n | DATA | - | CHAIN | s.1: widths | N is the chain's mode size; real sizes are masks.shape |
| N | DATA | - | CHAIN | s.1: widths | N is the chain's mode size; real sizes are masks.shape |
| r | DATA | - | CHAIN | s.1: widths | N is the chain's mode size; real sizes are masks.shape |
| uniform_structure | DATA | - | CHAIN | s.1 | nothing |
| tucker_ranks | MASKS | - | MASK | s.2 | ask the masks |
| tt_ranks | MASKS | - | MASK | s.2 | ask the masks |
| structure | MASKS | - | MASK | s.2: shape, ranks | ask the masks |
| size | MASKS | - | BOTH | s.1 (chain: N^d); s.2 (masks: prod(shape)) | same name, two numbers |
| data_size | MASKS | - | BOTH | s.1: nothing in a chain is padding; counts are the masks' (s.4) | chain counts stored entries; masks count marked ones |
| validate | SPLIT | - | BOTH | two objects | each checks itself; the fit of mask to chain is checked by functions taking both |
| __post_init__ | SPLIT | - | BOTH | two objects | each checks itself; the fit of mask to chain is checked by functions taking both |
| __repr__ | MASKS | - | BOTH | two objects | chain prints widths only |
| apply_masks | JOINT-IF-JUNK | 0 | REMOVED | s.3 | `masked(u, m)` |
| to_dense | HOST | 0 | UNCLEAR | s.4 "output cut to its real sizes" vs firm "compose" | legs r wide; see U1 |
| from_t3 | SPLIT | - | TAKES-MASK-HOST | s.4: change of form | returns (chain, masks); takes no mask; legs padded to r |
| to_t3 | HOST | - | TAKES-MASK-HOST | s.4; host rule | function of (chain, masks); concrete masks |
| reverse | SPLIT | 0 | BOTH | rule: two independent halves | call both; concatenate no longer refuses differing seam masks (slots in both) |
| segment | SPLIT | 0 | BOTH | rule: two independent halves | call both; concatenate no longer refuses differing seam masks (slots in both) |
| concatenate | SPLIT | 0 | BOTH | rule: two independent halves | call both; concatenate no longer refuses differing seam masks (slots in both) |
| squash_tails | JOINT | 0 | BOTH | s.4, s.6: chain closes with ones | vector r wide; chain closes every slot, so masked first; masks half sets closed ends to one slot |
| unscale_modes | JOINT-IF-JUNK | 0 | CHAIN | s.4: preserved by zero extension | mode_sizes check against `shape` has no object to check against |
| __mul__ | DATA | 0 | CHAIN | s.4; rule: 2*x, x/2, -x stay | nothing (masks unchanged, held apart) |
| __truediv__ | DATA | 0 | CHAIN | s.4; rule: 2*x, x/2, -x stay | nothing (masks unchanged, held apart) |
| __neg__ | DATA | 0 | CHAIN | s.4; rule: 2*x, x/2, -x stay | nothing (masks unchanged, held apart) |
| allclose | JOINT | 0 | CHAIN | s.4; firm: compose | u.masked(m1).allclose(v.masked(m2)); legs r wide; 'open' needs equal widths |
| corewise_equal | JOINT | - | BOTH | two independent halves | chain compares every slot; compose with masked; masks compared apart |
| __add__ | JOINT | 0 | REMOVED | s.1; rule: sum widens bonds, keeps legs | named sum function, returns (chain, masks); no leg-size refusal |
| __sub__ | JOINT | 0 | REMOVED | s.1; rule: sum widens bonds, keeps legs | named sum function, returns (chain, masks); no leg-size refusal |
| direct_sum | SPLIT | 0 | BOTH | rule: two halves | call both |
| sum_stack | JOINT | 0 | TAKES-MASK | rule for sums: named function returning (chain, masks) | new form; legs widened to k*r; leg masks OR over the summed axis |
| inner | JOINT | 0 | CHAIN | firm: compose | u.masked(m).inner(v.masked(m)); boundary matrices r x r_other; 'open' pairs slot k with slot k |
| norm | JOINT | 0 | CHAIN | firm: compose | u.masked(m).norm(); vectors r wide |
| entries | HOST | 0 | CHAIN | rule: engine knows no masks | u.masked(m); closing vectors/messages r wide; 'open' leg r wide |
| apply | HOST | 0 | CHAIN | rule: engine knows no masks | u.masked(m); closing vectors/messages r wide; 'open' leg r wide |
| probe | HOST | 0 | CHAIN | rule: engine knows no masks | as apply; returned PackedVectors can no longer carry `shape` as mode_sizes |
| apply_corewise_transpose | HOST | 0 | CHAIN | s.4: transpose of a chain function | returns unmasked cotangent; caller masks it (P_m F^T); messages r wide |
| entries_corewise_transpose | HOST | 0 | CHAIN | s.4: transpose of a chain function | returns unmasked cotangent; caller masks it (P_m F^T); messages r wide |
| probe_corewise_transpose | HOST | 0 | CHAIN | s.4: transpose of a chain function | returns unmasked cotangent; caller masks it (P_m F^T); messages r wide |
| pushforward | SPLIT | 0 | BOTH | two halves; s.4 | result legs 2r wide; data half must write zeros in the unused end blocks (today the masks close them); no direction-mask check |
| probe_corewise_tangent | HOST | 0 | CHAIN | s.4; rule: engine knows no masks | mask u and v first; messages r wide; no direction-mask check |
| apply_corewise_tangent | HOST | 0 | CHAIN | s.4; rule: engine knows no masks | mask u and v first; messages r wide; no direction-mask check |
| entries_corewise_tangent | HOST | 0 | CHAIN | s.4; rule: engine knows no masks | mask u and v first; messages r wide; no direction-mask check |
| probe_corewise_hessian | HOST | 0 | CHAIN | s.4: derivative | caller masks inputs and output; messages r wide |
| apply_corewise_hessian | HOST | 0 | CHAIN | s.4: derivative | caller masks inputs and output; messages r wide |
| entries_corewise_hessian | HOST | 0 | CHAIN | s.4: derivative | caller masks inputs and output; messages r wide |
| sum | JOINT-IF-JUNK | 0 | CHAIN | s.4 | u.masked(m).sum() |
| down_orthogonalize_tucker_cores | JOINT | 2 | TAKES-MASK | s.4: builds an orthonormal basis | mask required; returns (chain, masks); widths kept; zeros outside output mask |
| up_orthogonalize_tt_cores | JOINT | 2 | TAKES-MASK | s.4: builds an orthonormal basis | mask required; returns (chain, masks); widths kept; zeros outside output mask |
| left_orthogonalize_tt_cores | JOINT | 2 | TAKES-MASK | s.4: builds an orthonormal basis | mask required; returns (chain, masks); widths kept; zeros outside output mask |
| right_orthogonalize_tt_cores | JOINT | 2 | TAKES-MASK | s.4: builds an orthonormal basis | mask required; returns (chain, masks); widths kept; zeros outside output mask |
| is_left_orthogonal | JOINT | 2 | TAKES-MASK | s.4: tests a basis | mask argument required |
| is_right_orthogonal | JOINT | 2 | TAKES-MASK | s.4: tests a basis | mask argument required |
| minimal_ranks | MASKS | 3 | MASK | s.4: ranks are the masks' | ask the masks |
| oversampled_ranks | MASKS | 3 | MASK | s.4: ranks are the masks' | ask the masks |
| has_minimal_ranks | MASKS | 3 | MASK | s.4: ranks are the masks' | ask the masks |
| t3svd | HOST | 2 | TAKES-MASK | s.4; rule: keeps widths, returns new masks | widths kept; returns (chain, masks, svals) |
| has_shared_tucker_factors | JOINT-IF-JUNK | 0 | CHAIN | s.4: ties preserved by zero extension | compose with masked; the equal-group-masks check moves or goes |
| rank_adjustment_sweep | HOST | 2 | TAKES-MASK | s.4: changes ranks | widths kept; returns (chain, masks) |
| unstack | SPLIT | - | BOTH | rule: two halves | call both |
| stack | SPLIT | - | BOTH | rule: two halves | call both |
| contains_jax | DATA | - | CHAIN | plumbing | nothing (masks may be jax and may want the same) |
| to_jax | DATA | - | CHAIN | plumbing | nothing (masks may be jax and may want the same) |
| to_numpy | DATA | - | CHAIN | plumbing | nothing (masks may be jax and may want the same) |
| copy | DATA | - | CHAIN | plumbing | nothing (masks may be jax and may want the same) |
| zeros | MASKS | - | UNCLEAR | s.4 "random draw/change of form" does not cover them | see U2 |
| ones | MASKS | - | UNCLEAR | s.4 "random draw/change of form" does not cover them | see U2 |
| randn | MASKS | - | TAKES-MASK | s.4: random draw | returns (chain, masks) |
| save | SPLIT | - | TAKES-MASK-HOST | save/load of the pair | save(chain, masks) |
| load | SPLIT | - | TAKES-MASK-HOST | save/load of the pair | returns (chain, masks) |

## UT3FrameMasks

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| __post_init__ | MASKS | - | MASK | s.2 | also holds `shape` |
| data | MASKS | - | MASK | s.2 | also holds `shape` |
| __hash__ | MASKS | - | MASK | s.2 | as UT3Masks |
| __eq__ | MASKS | - | MASK | s.2 | as UT3Masks |

## UT3Frame

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| data | SPLIT | - | BOTH | two objects | 4 arrays; masks apart |
| d | DATA | - | BOTH | both halves have them | nothing |
| stack_shape | DATA | - | BOTH | both halves have them | nothing |
| N | DATA | - | CHAIN | s.1: widths | nothing |
| nD | DATA | - | CHAIN | s.1: widths | nothing |
| nU | DATA | - | CHAIN | s.1: widths | nothing |
| rL | DATA | - | CHAIN | s.1: widths | nothing |
| rR | DATA | - | CHAIN | s.1: widths | nothing |
| uniform_structure | DATA | - | CHAIN | widths only | nothing |
| coordinate_shapes | DATA | - | CHAIN | widths only | nothing |
| down_ranks | MASKS | - | MASK | s.2 | ask the masks |
| up_ranks | MASKS | - | MASK | s.2 | ask the masks |
| left_ranks | MASKS | - | MASK | s.2 | ask the masks |
| right_ranks | MASKS | - | MASK | s.2 | ask the masks |
| structure | MASKS | - | MASK | s.2 | ask the masks |
| size | MASKS | - | BOTH | as T3.size | same name, two numbers |
| data_size | DATA | - | CHAIN | already counts stored entries | nothing |
| apply_masks | JOINT-IF-JUNK | 0 | REMOVED | s.3 | a `masked` for frames (four stores) |
| orthogonality_residual | JOINT | 2 | TAKES-MASK | s.4: tests a basis | mask required |
| is_orthogonal | JOINT | 2 | TAKES-MASK | s.4: tests a basis | mask required |
| minimal_ranks | MASKS | 3 | MASK | rank arithmetic | ask the masks |
| has_minimal_ranks | MASKS | 3 | MASK | rank arithmetic | ask the masks |
| has_numerically_minimal_ranks | JOINT | 3 | TAKES-MASK | s.4: includes the basis test | mask required |
| tangent_space_dimension | MASKS | 3 | MASK | s.4: a count | ask the masks (concrete) |
| allclose | JOINT-IF-JUNK | 1 | CHAIN | s.4; compose | mask both first |
| from_t3frame | SPLIT | - | TAKES-MASK-HOST | s.4: change of form | returns (frame, masks) |
| to_t3frame | HOST | - | TAKES-MASK-HOST | s.4; host | takes the masks |
| reverse | SPLIT | 0 | BOTH | two halves | concatenate: differing seam masks no longer refused |
| segment | SPLIT | 0 | BOTH | two halves | concatenate: differing seam masks no longer refused |
| concatenate | SPLIT | 0 | BOTH | two halves | concatenate: differing seam masks no longer refused |
| squash_tails | JOINT | 0 | BOTH | s.4, s.6 | vectors rL / rR wide; mask first; masks half sets one slot |
| random_orthogonal | MASKS | 2 | TAKES-MASK | s.4: random draw, basis | returns (frame, masks) |
| random_orthogonal_like | MASKS | 2 | TAKES-MASK | s.4 | takes (frame, masks); widths should come from the frame, not from its ranks |
| save | SPLIT | - | TAKES-MASK-HOST | save/load of the pair | takes masks |
| load | SPLIT | - | TAKES-MASK-HOST | save/load of the pair | returns (frame, masks) |
| supercores | DATA | - | CHAIN | data | nothing |
| contains_jax | DATA | - | CHAIN | data | nothing |
| to_jax | DATA | - | CHAIN | plumbing | nothing |
| to_numpy | DATA | - | CHAIN | plumbing | nothing |
| copy | DATA | - | CHAIN | plumbing | nothing |
| __repr__ | MASKS | - | BOTH | two objects | widths only |
| validate | SPLIT | - | BOTH | two objects | each checks itself |
| __post_init__ | SPLIT | - | BOTH | two objects | each checks itself |
| unstack | SPLIT | - | BOTH | two halves | call both |
| stack | SPLIT | - | BOTH | two halves | call both |
| probe_transpose | HOST | 1 | CHAIN | s.4: transpose of a chain function | returns unmasked cotangent, caller masks; messages r wide |
| apply_transpose | HOST | 1 | CHAIN | s.4: transpose of a chain function | returns unmasked cotangent, caller masks; messages r wide |
| entries_transpose | HOST | 1 | CHAIN | s.4: transpose of a chain function | returns unmasked cotangent, caller masks; messages r wide |

## UT3BasePoint

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| __post_init__ | SPLIT | - | CHAIN | data object holds no masks | checks arrays only |
| validate | SPLIT | - | CHAIN | data object holds no masks | checks arrays only |
| tucker_centers | DATA | - | CHAIN | s.1 | nothing |
| tt_centers | DATA | - | CHAIN | s.1 | nothing |
| d | DATA | - | CHAIN | s.1 | nothing |
| stack_shape | DATA | - | CHAIN | s.1 | nothing |
| shape | MASKS | - | MASK | shape is part of the (frame) masks | ask the frame masks |
| data | SPLIT | - | CHAIN | data object | (frame arrays, centers) |
| to_jax | DATA | - | CHAIN | plumbing | nothing |
| to_numpy | DATA | - | CHAIN | plumbing | nothing |
| copy | DATA | - | CHAIN | plumbing | nothing |
| contains_jax | DATA | - | CHAIN | plumbing | nothing |
| size | MASKS | - | BOTH | as T3.size | same name, two numbers |
| data_size | DATA | - | CHAIN | counts stored entries | nothing |
| __repr__ | MASKS | - | CHAIN | data object | widths only |
| save | SPLIT | - | TAKES-MASK-HOST | save/load of the pair | takes frame masks |
| load | SPLIT | - | TAKES-MASK-HOST | save/load of the pair | returns (point, masks) |
| to_ut3 | SPLIT | 1 | BOTH | two halves | chain legs max(rL, rR) wide; T3 masks from frame masks |
| as_tangent | DATA | 1 | CHAIN | s.4 | nothing |
| consistency_residual | JOINT-IF-JUNK | 1 | CHAIN | s.4: preserved by zero extension | mask the point first |
| is_consistent | JOINT-IF-JUNK | 1 | CHAIN | s.4: preserved by zero extension | mask the point first |
| unstack | SPLIT | 0 | BOTH | two halves | call both |
| stack | SPLIT | 0 | BOTH | two halves | call both |
| reverse | SPLIT | 0 | BOTH | two halves | call both |
| segment | SPLIT | 0 | BOTH | two halves | call both |
| concatenate | SPLIT | 0 | BOTH | two halves | call both |
| squash_tails | JOINT | 0 | BOTH | s.4, s.6 | vectors rL / rR wide; mask first |
| allclose | JOINT-IF-JUNK | 1 | CHAIN | s.4; compose | mask both first |
| from_t3basepoint | SPLIT | - | TAKES-MASK-HOST | change of form | returns (point, masks) |
| to_t3basepoint | HOST | - | TAKES-MASK-HOST | host | takes masks |
| augmented | HOST | 3 | UNCLEAR | s.4: changes ranks, but widths come from counts today | see U3 |
| at_augmented_frame | JOINT | 3 | TAKES-MASK | s.4; s.5: two subspaces | takes old and new frame masks |

## _UniformCoordinatesAtFrame (UT3Tangent, UT3Cotangent)

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| __post_init__ | SPLIT | - | CHAIN | data object | checks arrays only |
| validate | SPLIT | - | CHAIN | data object | checks arrays only |
| tucker_coordinates | DATA | - | CHAIN | data | nothing |
| tt_coordinates | DATA | - | CHAIN | data | nothing |
| d | DATA | - | CHAIN | data | nothing |
| frame_stack_shape | DATA | - | CHAIN | data | nothing |
| tangent_stack_shape | DATA | - | CHAIN | data | nothing |
| stack_shape | DATA | - | CHAIN | data | nothing |
| shape | MASKS | - | MASK | shape is part of the (frame) masks | ask the frame masks |
| data | SPLIT | - | CHAIN | data object | no masks in the tuple |
| to_jax | DATA | - | CHAIN | plumbing | nothing |
| to_numpy | DATA | - | CHAIN | plumbing | nothing |
| copy | DATA | - | CHAIN | plumbing | nothing |
| contains_jax | DATA | - | CHAIN | plumbing | nothing |
| size | MASKS | - | BOTH | as T3.size | same name, two numbers |
| data_size | DATA | - | CHAIN | counts stored entries | nothing |
| __repr__ | MASKS | - | CHAIN | data object | widths only |
| __add__ | DATA | 1 | CHAIN | s.4: same frame, no widening | same-frame guard now compares unmasked frames |
| __sub__ | DATA | 1 | CHAIN | s.4: same frame, no widening | same-frame guard now compares unmasked frames |
| __mul__ | DATA | 1 | CHAIN | s.4 | nothing |
| __truediv__ | DATA | 1 | CHAIN | s.4 | nothing |
| __neg__ | DATA | 1 | CHAIN | s.4 | nothing |
| zeros | DATA | - | CHAIN | widths only | nothing |
| zeros_like | DATA | - | CHAIN | widths only | nothing |
| unit | MASKS | - | UNCLEAR | refusal of a padding index needs the mask | see U4 |
| save | SPLIT | - | TAKES-MASK-HOST | save/load of the pair | takes masks |
| load | SPLIT | - | TAKES-MASK-HOST | save/load of the pair | returns (vector, masks) |
| reverse | SPLIT | 0 | BOTH | two halves | call both |
| segment | SPLIT | 0 | BOTH | two halves | call both |
| concatenate | SPLIT | 0 | BOTH | two halves | call both |
| unstack_frame | SPLIT | 0 | BOTH | two halves | call both |
| stack_frame | SPLIT | 0 | BOTH | two halves | call both |
| sum_tangents | DATA | 1 | CHAIN | s.4; acts on K only | nothing |
| unstack_tangents | DATA | 1 | CHAIN | s.4; acts on K only | nothing |
| stack_tangents | DATA | 1 | CHAIN | s.4 | same-frame guard compares unmasked frames |

## UT3Tangent

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| to_ut3 | JOINT-IF-JUNK | 1 | BOTH | two halves; s.4 | legs rR+rL wide, bonds rR+rL; masks half concatenates the frame masks |
| to_dense | HOST | 1 | UNCLEAR | as T3.to_dense | see U1 |
| squash_tails | JOINT | 0 | BOTH | s.4, s.6 | vectors rL / rR wide; mask first |
| gauged | JOINT-IF-JUNK | 2 | TAKES-MASK | s.4: tier 2 | mask required; zeros outside |
| gauge_residual | JOINT-IF-JUNK | 2 | TAKES-MASK | s.4: checks of gauge | mask required |
| is_gauged | JOINT-IF-JUNK | 2 | TAKES-MASK | s.4: checks of gauge | mask required |
| coordinate_dot | JOINT-IF-JUNK | 1 | CHAIN | firm: compose | mask the vectors first |
| coordinate_norm | JOINT-IF-JUNK | 1 | CHAIN | firm: compose | mask the vectors first |
| normalized | JOINT-IF-JUNK | 2 | TAKES-MASK | s.4: needs an orthonormal frame, gauges | mask required (one, shared by both in allclose, s.5) |
| allclose | JOINT-IF-JUNK | 2 | TAKES-MASK | s.4: needs an orthonormal frame, gauges | mask required (one, shared by both in allclose, s.5) |
| probe | HOST | 1 | CHAIN | rule: engine knows no masks | mask frame and vector first; messages r wide |
| apply | HOST | 1 | CHAIN | rule: engine knows no masks | mask frame and vector first; messages r wide |
| entries | HOST | 1 | CHAIN | rule: engine knows no masks | mask frame and vector first; messages r wide |
| align_augmented | HOST | 3 | UNCLEAR | as augmented | see U3 |
| to_t3tangent | HOST | - | TAKES-MASK-HOST | change of form | takes masks |
| from_t3tangent | SPLIT | - | TAKES-MASK-HOST | change of form | returns (tangent, masks) |

## UT3Cotangent

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| pair | JOINT-IF-JUNK | 2 | TAKES-MASK | s.4: orthonormal frame, gauges; s.5 | one mask for both operands |
| coordinate_dot | JOINT-IF-JUNK | 1 | CHAIN | firm: compose | mask first |
| allclose | JOINT-IF-JUNK | 2 | TAKES-MASK | s.4: projects | one mask argument |
| to_t3cotangent | HOST | - | TAKES-MASK-HOST | change of form | takes masks |
| from_t3cotangent | SPLIT | - | TAKES-MASK-HOST | change of form | returns (cotangent, masks) |

## uniform_tangent_vectors module functions

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| ut3_orthogonal_representations | JOINT | 2 | TAKES-MASK | s.4: builds a basis | takes (x, m); returns (base point, frame masks); widths kept |
| ut3svd_orthogonal_representations | HOST | 2 | TAKES-MASK | s.4; T3-SVD keeps widths | returns (base point, masks, svals, svals); no longer host |
| ufv_aligned_augmented_frame | JOINT | 3 | TAKES-MASK | s.4: changes ranks; widths are level_widths | takes old masks; returns (frame, masks, movements) |

## _UniformCorewiseCoordinates

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| __post_init__ | SPLIT | - | CHAIN | data object, carries no masks | no shape/masks fields |
| validate | SPLIT | - | CHAIN | data object, carries no masks | no shape/masks fields |
| tucker_coordinates | DATA | - | CHAIN | data | nothing |
| tt_coordinates | DATA | - | CHAIN | data | nothing |
| d | DATA | - | CHAIN | data | nothing |
| stack_shape | DATA | - | CHAIN | data | nothing |
| contains_jax | DATA | - | CHAIN | data | nothing |
| data_size | DATA | - | CHAIN | data | nothing |
| data | SPLIT | - | CHAIN | data object | the two arrays only |
| __repr__ | MASKS | - | CHAIN | data object | widths only |
| to_jax | DATA | - | CHAIN | plumbing | nothing |
| to_numpy | DATA | - | CHAIN | plumbing | nothing |
| copy | DATA | - | CHAIN | plumbing | nothing |
| __add__ | DATA | 1 | CHAIN | s.4 | nothing (masks were never compared by + -) |
| __sub__ | DATA | 1 | CHAIN | s.4 | nothing (masks were never compared by + -) |
| __mul__ | DATA | 1 | CHAIN | s.4 | nothing (masks were never compared by + -) |
| __truediv__ | DATA | 1 | CHAIN | s.4 | nothing (masks were never compared by + -) |
| __neg__ | DATA | 1 | CHAIN | s.4 | nothing (masks were never compared by + -) |
| allclose | JOINT-IF-JUNK | 1 | CHAIN | firm: compose | mask first |
| zeros | DATA | - | CHAIN | widths of x | takes a chain; no masks carried |
| save | SPLIT | - | TAKES-MASK-HOST | save/load of the pair | takes masks (or saves arrays alone) |
| load | SPLIT | - | TAKES-MASK-HOST | save/load of the pair | returns (vector, masks) |
| unstack | SPLIT | - | BOTH | two halves | the masks no longer broadcast over K by themselves |
| stack | SPLIT | - | BOTH | two halves | the masks no longer broadcast over K by themselves |

## UT3CorewiseTangent

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| coordinate_dot | JOINT-IF-JUNK | 1 | CHAIN | firm: compose | mask first |
| coordinate_norm | JOINT-IF-JUNK | 1 | CHAIN | firm: compose | mask first |
| to_t3corewisetangent | HOST | - | TAKES-MASK-HOST | change of form | takes masks |
| from_t3corewisetangent | JOINT | - | TAKES-MASK-HOST | change of form | takes the point's masks |

## UT3CorewiseCotangent

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| pair | JOINT-IF-JUNK | 1 | CHAIN | firm: compose | mask first |
| to_t3corewisecotangent | HOST | - | TAKES-MASK-HOST | change of form | takes masks |
| from_t3corewisecotangent | JOINT | - | TAKES-MASK-HOST | change of form | takes the point's masks |

## UT3Weights

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| supercores | DATA | - | CHAIN | data | nothing |
| n | DATA | - | CHAIN | data | nothing |
| r | DATA | - | CHAIN | data | nothing |
| d | DATA | - | BOTH | both halves have them | nothing |
| stack_shape | DATA | - | BOTH | both halves have them | nothing |
| data | SPLIT | - | BOTH | two objects | arrays; masks apart (UT3Masks) |
| tucker_ranks | MASKS | - | MASK | s.2 | ask the masks |
| tt_ranks | MASKS | - | MASK | s.2 | ask the masks |
| validate | SPLIT | - | BOTH | two objects | each checks itself |
| __post_init__ | SPLIT | - | BOTH | two objects | each checks itself |
| __repr__ | DATA | - | CHAIN | data | nothing |
| has_shared_tucker_weights | JOINT-IF-JUNK | 0 | CHAIN | s.4: preserved by zero extension | mask first |
| reciprocal | JOINT | 0 | TAKES-MASK | s.4: needs nonzero entries, not preserved by zeros | takes masks; zeros outside |
| sqrt | JOINT | 0 | UNCLEAR | value preserved, derivative not | see U5 |
| concatenate | SPLIT | 0 | BOTH | two halves | call both |
| kronecker | SPLIT | 0 | BOTH | two halves | call both |
| allclose | JOINT-IF-JUNK | 0 | CHAIN | compose | mask first |
| corewise_equal | JOINT | - | BOTH | two halves | compose with masked; masks compared apart |
| from_ut3svd | HOST | 2 | TAKES-MASK | s.4; T3-SVD keeps widths | returns (weights, masks); n=, r= growth is from explicit integers |
| reverse | SPLIT | - | BOTH | two halves | call both |
| unstack | SPLIT | - | BOTH | two halves | call both |
| stack | SPLIT | - | BOTH | two halves | call both |
| from_t3weights | SPLIT | - | TAKES-MASK-HOST | change of form | returns (weights, masks) |
| to_t3weights | HOST | - | TAKES-MASK-HOST | change of form | takes masks |

## UT3FrameWeightsMasks

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| __post_init__ | MASKS | - | MASK | s.2 | nothing |
| data | MASKS | - | MASK | s.2 | nothing |
| __hash__ | MASKS | - | MASK | s.2 | nothing |
| __eq__ | MASKS | - | MASK | s.2 | nothing |

## UT3FrameWeights

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| supercores | DATA | - | CHAIN | data | nothing |
| nD | DATA | - | CHAIN | data | nothing |
| nU | DATA | - | CHAIN | data | nothing |
| rL | DATA | - | CHAIN | data | nothing |
| rR | DATA | - | CHAIN | data | nothing |
| d | DATA | - | BOTH | both halves have them | nothing |
| stack_shape | DATA | - | BOTH | both halves have them | nothing |
| data | SPLIT | - | BOTH | two objects | masks apart |
| down_ranks | MASKS | - | MASK | s.2 | ask the masks |
| up_ranks | MASKS | - | MASK | s.2 | ask the masks |
| left_ranks | MASKS | - | MASK | s.2 | ask the masks |
| right_ranks | MASKS | - | MASK | s.2 | ask the masks |
| validate | SPLIT | - | BOTH | two objects | each checks itself |
| __post_init__ | SPLIT | - | BOTH | two objects | each checks itself |
| __repr__ | DATA | - | CHAIN | data | nothing |
| reciprocal | JOINT | 0 | TAKES-MASK | s.4 | takes masks |
| sqrt | JOINT | 0 | UNCLEAR | as UT3Weights.sqrt | see U5 |
| concatenate | SPLIT | 0 | BOTH | two halves | call both |
| kronecker | SPLIT | 0 | BOTH | two halves | call both |
| from_ut3weights | SPLIT | 0 | BOTH | two halves | call both |
| from_t3frameweights | SPLIT | - | TAKES-MASK-HOST | change of form | returns (weights, masks) |
| allclose | JOINT-IF-JUNK | 0 | CHAIN | compose | mask first |
| corewise_equal | JOINT | - | BOTH | two halves | masks compared apart |
| to_t3frameweights | HOST | - | TAKES-MASK-HOST | change of form | takes masks |

## experimental/weights.py module functions (uniform paths)

| method | today | tier | new home | why | what changes for the caller |
|---|---|---|---|---|---|
| ut3_absorb_weights | DATA | 0 | CHAIN | s.4 | nothing (weights' masks already ignored) |
| ut3_weighted_norm | JOINT | 0 | CHAIN | firm: compose | mask x first |
| ut3_weighted_inner | JOINT | 0 | CHAIN | firm: compose | mask x first |
| absorb_weights | DATA | 1 | CHAIN | s.4 | the unused mask argument goes |
| weighted_norm | JOINT-IF-JUNK | 1 | CHAIN | firm: compose | mask v first |
| weighted_inner | JOINT-IF-JUNK | 1 | CHAIN | firm: compose | mask first; same-frame guard compares unmasked frames |

## 1. Counts per home

| class | CHAIN | MASK | BOTH | TAKES-MASK | TAKES-MASK-HOST | REMOVED | UNCLEAR | total |
|---|---|---|---|---|---|---|---|---|
| UT3Masks | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| UniformTuckerTensorTrain | 30 | 6 | 17 | 10 | 4 | 3 | 3 | 73 |
| UT3FrameMasks | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| UT3Frame | 17 | 8 | 13 | 5 | 4 | 1 | 0 | 48 |
| UT3BasePoint | 17 | 1 | 8 | 1 | 4 | 0 | 1 | 32 |
| _UniformCoordinatesAtFrame (UT3Tangent, UT3Cotangent) | 25 | 1 | 6 | 0 | 2 | 0 | 1 | 35 |
| UT3Tangent | 5 | 0 | 2 | 5 | 2 | 0 | 2 | 16 |
| UT3Cotangent | 1 | 0 | 0 | 2 | 2 | 0 | 0 | 5 |
| uniform_tangent_vectors module functions | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 3 |
| _UniformCorewiseCoordinates | 20 | 0 | 2 | 0 | 2 | 0 | 0 | 24 |
| UT3CorewiseTangent | 2 | 0 | 0 | 0 | 2 | 0 | 0 | 4 |
| UT3CorewiseCotangent | 1 | 0 | 0 | 0 | 2 | 0 | 0 | 3 |
| UT3Weights | 6 | 2 | 11 | 2 | 2 | 0 | 1 | 24 |
| UT3FrameWeightsMasks | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| UT3FrameWeights | 7 | 4 | 9 | 1 | 2 | 0 | 1 | 24 |
| experimental/weights.py module functions (uniform paths) | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| **all** | 137 | 34 | 68 | 29 | 28 | 4 | 9 | 309 |

## 2. The UNCLEAR rows

| id | rows | reading A | reading B |
|---|---|---|---|
| U1 | `UniformTuckerTensorTrain.to_dense`, `UT3Tangent.to_dense` | CHAIN: multilinear, so the user composes `u.masked(m).to_dense()` and gets `(N,...,N)` (legs r wide), the marked tensor extended by zeros (s.3). | TAKES-MASK: today's output is `shape`-sized, and s.4 lists "an output cut to its real sizes" as a change of form. Since `shape` is static the cut could also be a separate slicing step after A. |
| U2 | `zeros`, `ones` | TAKES-MASK family (constructors returning `(chain, masks)` from shape and ranks, as today); `ones` needs a mask, because ones on every slot is a different tensor. | CHAIN constructors from widths, with masks built separately by the masks class; s.4's list ("a random draw") names neither. |
| U3 | `UT3BasePoint.augmented`, `UT3Tangent.align_augmented` | TAKES-MASK: target ranks are explicit integers, widths come from input widths plus explicit integers, masks mark what is used (traced masks then work). | TAKES-MASK-HOST: today the output widths are the largest completion count (target minus the old mask counts; `uniform_augmented_frames.py:260-262, 935-937`), so the shape is the ranks and the masks must be concrete. |
| U4 | `_UniformCoordinatesAtFrame.unit` | CHAIN: a unit vector at any slot, masked by the caller (s.4). | TAKES-MASK(-HOST): it raises today for an index in the padding (`uniform_tangent_vectors.py`, `unit`), a precondition that needs a mask and concrete values. |
| U5 | `UT3Weights.sqrt`, `UT3FrameWeights.sqrt` | CHAIN: `sqrt(0) = 0`, so the function is preserved by zero extension (s.4). | TAKES-MASK: its derivative at the zero slots is infinite, and `where(mask, ...)` is what keeps the gradient finite (`weights_backend.py:537-543`); composing `sqrt(masked(w))` differentiates to nan. |

## 3. Catches in the statement, read by the letter

| # | method(s) | sentence / rule | what goes wrong or surprises |
|---|---|---|---|
| 1 | every "compose" row on frames, coordinates, corewise vectors, weights | s.2, s.3 | `masked` and the mask are defined for a T3 network. A frame has four stores, coordinates live at frame masks, corewise vectors carry a stack K the mask does not have. Each needs its own `masked`, broadcasting over K. A masked frame is also no longer orthonormal on its unmarked slots. |
| 2 | `norm`, `inner` (`use_orthogonalization=True`), `allclose` | s.4 "those that build or test an orthonormal basis" vs the firm "compose" | They orthogonalize inside (`ut3_linalg.py:685-693, 762-768`). By the letter of s.4 they take a mask; by the ruling they do not. The intended test must be the result and preconditions, not the method used. Without masks the inner QR runs on rank-deficient blocks. |
| 3 | `pushforward` | s.1, s.4 | The chain half is not the derivative unless it writes zeros in the unused end blocks: today bond 0 and bond d are closed by the masks (`ut3_operations.py:240-247`), and closing all 2r leg slots with ones would add `[[G, dG],[0, G]]` over both rows. |
| 4 | `pushforward`, `UT3Tangent.to_ut3` / `to_dense` / `probe`, the sum function, `sum_stack` | s.1 + "a leg of its real length is a type error" | The result's legs are 2r (or rR+rL, ordered `[R | L]`, `utv_operations.py`, `utv_to_ut3`; or k*r) wide. A closing vector that fits the operand does not fit the result; the caller must know the block layout, and it differs between `to_ut3` and the sum (which keeps a shared leg in the first r slots, padded). |
| 5 | the sum function (`__add__`'s replacement) | "a leg shared by two chains: the slots marked in either; not refused" | Today `x + y` pairs real leg slots in order and raises on different real leg sizes (`ut3_linalg.py:196-199`). Then slot k is added to slot k: legs of ranks 2 and 3, or with differently placed gaps, sum without complaint to a different tensor. |
| 6 | `concatenate` of frames and base points | "two chains joined at a bond whose masks differ: the slots marked in both" | For a frame, intersecting the seam mask removes slots its cores were orthonormal over, so the result is silently not a frame. Today it raises (`ufv_operations.py:491-496`). |
| 7 | tangent `+ -`, `stack_tangents`, `coordinate_dot`, `pair`, `weighted_inner` | s.5; guard | The same-frame guard compares masked supercores today. A CHAIN method has no mask, so it compares every slot: frames equal on marked slots but differing in junk (or holding nan) raise. |
| 8 | `probe`, tangent `probe`, `unscale_modes`, the probe transposes | "`shape` is part of the masks"; "a uniform T3's mode sizes are (N,...,N)" | `PackedVectors.mode_sizes` is checked against, and set from, `self.shape`. A chain has no `shape`: packed data of real mode sizes would be refused, or the check and the field must change. |
| 9 | `size`, `data_size` | s.1 | One name, two numbers: `N^d` and stored entries on the chain, `prod(shape)` and marked entries on the masks. |
| 10 | `has_shared_tucker_factors`, `CorewiseGeometry.base_point` / `retract` / `riesz` with sharing | s.4 | Tying is preserved by zero extension only when the group's Tucker masks agree. That is a condition on masks in functions that otherwise take none (today `sharing.py:959-964`). |
| 11 | `rank_adjustment_sweep`, `t3svd`, `ut3_orthogonal_representations(already_left_orthogonal=True)`, `ufv_aligned_augmented_frame`, `augmented` | "uses its values only in arithmetic at shapes fixed by the widths" | Mask values choose code paths today: gappy reorder (`ut3_masking.py:190-193`), extra orthogonalization when `n_i > N_i` (`ut3_svd.py:231-232`), early returns (`uniform_augmented_frames.py:1297-1301`), the zero-old-point branch. These need rewriting or need concrete masks. |
| 12 | `random_orthogonal_like`, `t3svd`, `rank_adjustment_sweep`, `minimal_ranks` | "widths from inputs' widths and explicit integers, never from ranks" | `random_orthogonal_like` and the sweep derive widths from ranks today (cut to the largest new rank, `ut3_svd.py:301-305`). Keeping widths changes array shapes that tests and callers rely on. |
| 13 | `reciprocal`, `sqrt` | s.4 | A diagonal of weights on an edge is not a T3, and "extended by zeros" breaks `1/w` although neither basis, form nor ranks are involved. s.4's three families do not list it (I put `reciprocal` in TAKES-MASK by the first clause). |
| 14 | `consistency_residual`, `allclose` | s.4 | Preserved by zero extension only for masked inputs: junk that was ignored now counts, so composing is required, not optional, and a bare call returns a plausible wrong verdict. |

## 4. Signatures that mention boundary legs, closing vectors or messages (these become r wide)

| class | methods |
|---|---|
| UniformTuckerTensorTrain, `left_boundary` / `right_boundary` | `to_dense`, `squash_tails`, `allclose`, `inner` (matrices), `norm` |
| UniformTuckerTensorTrain, `incoming_left` / `incoming_right` | `entries`, `apply`, `probe`, `apply_/entries_/probe_corewise_transpose`, `probe_/apply_/entries_corewise_tangent`, `probe_/apply_/entries_corewise_hessian` |
| UT3Frame | `squash_tails` (boundaries); `probe_transpose`, `apply_transpose`, `entries_transpose` (messages) |
| UT3BasePoint | `squash_tails` |
| UT3Tangent | `to_dense`, `squash_tails` (boundaries); `probe`, `apply`, `entries` (messages) |
| manifold.py | `ManifoldGeometry.project_ambient`, `SharedManifoldGeometry.project_ambient` (`left_boundary`/`right_boundary`, for a dense z only; refused on the uniform layer) |
| implicit ones, no argument | `sum`, `ut3_weighted_norm`, `ut3_weighted_inner` |

Frames have two leg widths, `rL` on the left and `rR` on the right: "r wide" means `rL[0]` and `rR[d]` there.

## 5. manifold.py: public methods that accept uniform objects

| geometry | method | tier | takes a mask? | note |
|---|---|---|---|---|
| ManifoldGeometry | `base_point` | 2 | yes | returns (base point, frame masks) |
| | `riesz` | 2 | yes | |
| | `inner`, `norm` | 2 | yes | one mask for both operands of `inner` (s.5) |
| | `retract` | 3 | yes | widths of x kept |
| | `project_ambient` | 2 | yes | two subspaces: the frame's mask and z's own (s.5); z can also be passed `masked` |
| | `transport` | 2 | yes, two | source and target frames (s.5) |
| | `randn` | 2 | yes | random draw and projection; `zero_padding=` collides with "zeros outside the output mask" |
| SharedManifoldGeometry | `base_point` | 2 | yes | ties, then orthogonalizes; group masks equal |
| | `shared_frame_data` | 2 | yes | computed from the centers in the masked subspace |
| | `riesz`, `inner`, `norm` | 2 | yes | `inner`/`norm` delegate to MANIFOLD |
| | `retract` | 3 | yes | |
| | `project_ambient`, `randn`, `project_tied` | 2 | yes | |
| | `transport` | 2 | yes, two | |
| | `groups` | - | no | takes a `shape` (from the masks), not a uniform object |
| CorewiseGeometry | `base_point` | 0 | no (see catch 10) | ties Tucker factors with sharing, else returns x |
| | `riesz` | 1 | no (catch 10) | the output is not masked: by s.4 the caller's gradient is masked on the way out |
| | `inner`, `norm` | 1 | no | compose |
| | `retract` | 1 | no | today's "v at a point of other ranks" refusal goes with the vectors' masks |
| | `randn` | - | yes | a random draw (s.4) |

So a generic optimizer would call one geometry that wants a mask and one that mostly does not.
