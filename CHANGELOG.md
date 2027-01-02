# Changelog

All notable changes to T3Toolbox are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/); versions are `YYYY.MINOR.PATCH`.

## Unreleased

### Changed — breaking

- **The ragged augmented frames are rewritten**, with an alignment that runs at larger ranks until its last pass.

  | Before | Now |
  |---|---|
  | `fv_augmented_frame(old_frame, n, r)` | `fv_augment_frame(old_frame, down_ranks, up_ranks, left_ranks, right_ranks)` -> `frame, (X_L, X_R), (Y_L, Y_R)`; the ranks are `compute_orthogonal_representation_ranks(N, n, r)` |
  | `fv_aligned_augmented_frame(old_frame, n, r, hint, project)` of the backend | the same with these four ranks, `hint, hint_values` -> `frame, (X_L, X_R), (Y_L, Y_R), movements`. Its parts: `fv_oversample_ranks`, `fv_align_frame` |
  | `project(frame, hint)` of the frontend's `fv_aligned_augmented_frame`, a `T3Tangent` | `hint_values(frame, hint)`, a `T3Cotangent`; a vector is a `TypeError`. For `MANIFOLD.project_ambient` write `ambient_to_cotangent` |
  | `fv_empty_frame(shape, stack_shape, use_jax)` | `fv_empty_frame(shape, left_leg_size, right_leg_size, stack_shape, use_jax)` |
  | `T3Tangent.align_augmented`, `tv_align_augmented_frame` | removed: one step alone, with no replacement |
  | `alternate=` | removed, on both layers: an update of every core at once can fall into a cycle |

  - **The schedule.** By default 8 passes at the target ranks plus 5, then one that cuts to the target ranks (`oversampled_passes=8`, `max_passes=9`); it was 2, the cut, and up to 7 more. The passes before the
    cut alternate between the two halves of the cores as well. On small random problems the new one held between 0 and 5 % more of the hint. `augmented_start` has these defaults too, on both layers,
    where it had 2 and 10.
  - A `max_passes` that leaves no pass for the cut raises `ValueError`, also in `augmented_start`; `max_passes=0` gives the random start as before.
  - **The backend functions take any old frame, with boundary legs of any size, and stacks**, and return the matrices that connect the new frame to the environment of the old one. Two limitations stay in the
    frontend: legs of size 1, and no stack for the alignment.
  - **A hint may reach beyond the ends of the chain** in the backend functions (`beyond_a`, `beyond_b` of `hint_values`).
  - The random vectors of a start differ from those before in a stack, whose elements have their own now. From a seed the others are the same.

- **The uniform augmented frames are rewritten.** The old vectors stay in their slots, and new ones go after the last real slot of each edge; what a frame is grown to is said by its masks. The schedule
  is the ragged one.

  | Before | Now |
  |---|---|
  | `ufv_augmented_frame(old_frame, shape, old_masks, n, r)` -> `frame, masks, split` | `ufv_augment_masks(shape, old_masks, down_ranks, up_ranks, left_ranks, right_ranks, nD, nU, rL, rR)`, then `ufv_augment_frame(old_frame, shape, old_masks, new_masks)` -> `frame, (X_L, X_R), (Y_L, Y_R)` |
  | `ufv_aligned_augmented_frame(old_frame, shape, old_masks, n, r, hint, project, level_widths)` -> `frame, masks, movements` | the same with the four ranks and the four widths, `hint, hint_values` -> `frame, masks, (X_L, X_R), (Y_L, Y_R), movements`. Its parts: `ufv_oversample_masks`, `ufv_align_frame` |
  | `ufv_augmented_centers(old_centers, frame, shape, old_coordinate_masks, frame_masks)` | `ufv_augmented_centers(old_centers, shape, old_masks, nD, nU, rL, rR)`, with the masks of the old frame; `None` for the zero tensor is now the centers of width 0 |
  | `ufv_empty_frame(shape, N, stack_shape, use_jax, legs)` | `ufv_empty_frame(shape, N, stack_shape, left_leg, right_leg, use_jax)` |
  | `uniform_augmented_frames.ufv_compact_frame` | `ufv_operations.ufv_compact_frame` |
  | `ufv_orthonormalized(..., split=)` | no `split` |
  | `ut3.augmented_base_point(x, masks, n, r, tucker_block=, tt_block=)` -> `p, masks, split` | `ut3.augmented_base_point(x, masks, n, r, level_widths)` -> `p, masks` |
  | `ut3.aligned_augmented_frame(..., hint, project, ...)` | `hint_values(frame, masks, hint)` in place of `project`. It returns a covector, as the transposes of the sampling maps do, and not a vector: `TypeError` |
  | `ut3.tangent_align_augmented`, `utv_align_augmented_frame` | removed: one step alone, with no replacement |
  | `UT3BasePoint.augmented`, `UT3BasePoint.at_augmented_frame`, `UT3Tangent.align_augmented`, `uniform_tangent_vectors.ufv_aligned_augmented_frame` | removed: `ut3.augmented_base_point`, `ut3.base_point_at_augmented_frame`, `ut3.aligned_augmented_frame` |

  - **The backend functions take boundary legs of any size, and stacks**, and a hint may reach beyond the ends of the chain.
  - **From the zero tensor the start is a random frame**, before it is aligned, on both layers.
  - The alignment works in arrays that are as wide as the result plus the oversampling. They were about twice as wide.

- **The uniform layer: a boundary leg is as wide as the bonds, and slot `k` of it is component `k` of what stands beyond it; the padded widths of a result do not depend on its
  ranks.** What closes a leg had the leg's number of real slots, several functions reordered those slots or cut the arrays to the new ranks, and `+` shared the legs of its operands.
  The rules and examples: `docs/boundary_legs.md`, "The uniform layer". What to write instead, for uniform `x` and `y`:

  | Before | Now |
  |---|---|
  | a closing vector `a` of length `tt_ranks[0]` | one of length `r`, an entry for each slot; where `x` was made by `from_t3`, `np.pad(a, (0, x.r - len(a)))` |
  | `x + y`, `x - y`, `sum([x, y])`: each raises `TypeError` now | `x.direct_sum(y)`, `x.direct_sum(-y)`, closed with ones by default |
  | `x + y` in a known environment | `x.direct_sum(y).squash_tails(np.concatenate([a_x, a_y]), np.concatenate([b_x, b_y]))`, the operands' closing vectors joined end to end |
  | `(x + y).t3svd(...)` | `x.direct_sum(y).squash_tails().t3svd(...)` |
  | `x.sum_stack(axis)` | `x.direct_sum_stack(axis)` |
  | `x.t3svd(...)[0]`, for its smaller arrays | the same, then `.narrowed(n=, r=)` |
  | `UT3BasePoint.augmented` or `augmented_start` at ranks above the padded widths | widen the old point first, `x_old.widened(n=, r=)` |
  | `ut3_add`, `ut3_sum_stack`, `ut3_pad_ranks` | `ut3_direct_sum`, `ut3_direct_sum_stack`, `ut3_widened` |
  | `utv_project_ut3_onto_tangent_space(new_frame, utv_to_ut3(frame, u))` | the same, with the masks beside the cores, and `left_boundary, right_boundary = utv_to_ut3_boundaries(frame, u, 'open', 'open')` |
  | `ut3_masking.ut3_end_slots` | removed; `np.flatnonzero` of an end mask |
  | `ut3_operations.ut3_leaf_structure(d)` | removed; `(None, None, (None,) * d, (None, None))` |

  - **What meets a leg is `r` wide**: a closing vector (`left_boundary=`, `right_boundary=`, `incoming_left=`, `incoming_right=`), each part of a `BoundaryMessage`, coming in or going
    out, and an `'open'` leg, of a result or of a transpose's seed. Entries at slots that are not real are ignored, and zero in an open leg. `'ones'` is as before. A stack
    whose elements have legs of different sizes takes all of these, where a vector or an open leg was refused.
    The two conversions to a dense tensor of `t3toolbox.uniform` are the exception: in `ut3.to_dense` and `ut3.tangent_to_dense` an `'open'` leg is an axis over its real slots only, as
    on the ragged layer, and a stack with an open leg raises `ValueError` (convert its elements one at a time, with `map_over_stack`).
  - **Where two legs meet, slot `k` meets slot `k`, and the same slots must be real in both** (`ValueError` otherwise, with the legs and the slots): `inner` and `allclose` with an open leg,
    `project_ambient`, `transport`, `at_augmented_frame`, the seams of `concatenate`, and the `base_point=` of `local_model` with its point. The widths may differ. The backend's inner
    products and their derivatives take no masks and compare nothing: their caller does, with `ut3_masking.ut3_require_same_slots`. The inner
    products and the projections paired the `k`-th real slot of one with the `k`-th of the other, and raised where the counts differed. A matrix between two legs is `(r, r_other)`. `project_ambient(frame, v.to_ut3())` is refused; say how the chain is attached, with `left_boundary, right_boundary = v.to_ut3_boundaries('open', 'open')`.
  - **No function moves a leg's slots.** `t3svd`, `rank_adjustment_sweep`, `MANIFOLD.retract`, `uniform_minimal`, `ufv_compact_frame`, `ufv_aligned_augmented_frame`, and what is built on
    them, return the input's end masks, gaps included; interior bonds and Tucker edges still come out with their real slots first. So the singular values `ss_tt` are read through the
    masks at every bond. A fit or an `augmented_start` takes a start whose legs have one real slot each, wherever it is.
  - **The T3 of a tangent (`UT3Tangent.to_ut3`, `utv_to_ut3`) has one form of core at every site, `[[L, H], [0, R]]`**, the two end sites included: a bond is `[left | right]`, where it was
    `[right | left]`. So the left leg is in the first block and the right leg in the second, as in `pushforward`, and closing vectors `a`, `b` of the point become `(a, 0)` and `(0, b)`. New, beside
    each: the closing vectors (`UT3Tangent.to_ut3_boundaries`, `UniformTuckerTensorTrain.pushforward_boundaries`, `utv_to_ut3_boundaries`, `ut3_pushforward_boundaries`; the last two take the supercores of the frame or of the T3). With `'open'`
    they give the matrices `(I, 0)` and `(0, I)`, which join the chain to an object on the point's legs: `project_ambient` of a uniform T3 and `utv_project_ut3_onto_tangent_space` take them as
    `left_boundary=`, `right_boundary=`, new there.
  - **On the uniform layer, the boundary legs of the T3 of a tangent and of a pushforward have both blocks real, like every bond** (`tangent_to_ut3`, `pushforward`, `utv_to_ut3_masks`,
    `ut3_pushforward_masks`). The chain is the coefficient of `ε` in `(a + ε a')(X + ε dX)(b + ε b')`: closed with `(a, a')` and `(b', b)` it is `a dX b + a' X b + a X b'`, so a message with a part of
    order `ε` can be handed to it. Closed with ones by default, `ut3.to_dense(y, y_masks)`, it was the tensor of the vector; now ones would close both blocks. Write
    `ut3.to_dense(y, y_masks, *ut3.tangent_to_ut3_boundaries(v))`, or `*ut3.pushforward_boundaries(x, v)`. `utv_to_ut3` no longer has a numerical scale, which
    multiplied the terms of order `ε`. (`docs/boundary_legs.md`, "The T3 of a tangent")
  - **The ragged T3 of a tangent (`T3Tangent.to_t3`, `tv_to_t3`) orders its bond blocks as the uniform one and `pushforward` do**, `[[L, H], [0, R]]`, where it had `[[R, 0], [H, L]]`. The tensor
    is the same.
  - **The ragged T3 of a tangent and `TuckerTensorTrain.pushforward` have two blocks at every bond, the two boundary legs included** (`T3Tangent.to_t3`, `tv_to_t3`, `t3_pushforward`): the
    legs of the T3 of a tangent have sizes `rL[0] + rR[0]` and `rL[d] + rR[d]`, where they were `rL[0]` and `rR[d]`; those of `pushforward` are twice the T3's. The point's left leg is the first
    block on the left, and its right leg the second block on the right; the other two are for the message of a neighbouring piece. **`v.to_t3().to_dense()` is therefore no longer the tensor of
    `v`, also where the legs of the point have size 1, and nothing raises**: take `v.to_dense()`, or close it as `v.to_t3().to_dense(*v.to_t3_boundaries())`, or first `v.to_t3().squash_tails(*v.to_t3_boundaries())` to add
    it, compare it or project it. New: `T3Tangent.to_t3_boundaries`, `TuckerTensorTrain.pushforward_boundaries`, and in the backend `tv_to_t3_boundaries`, `t3_pushforward_boundaries`, which take the
    closing vectors of the point (default: ones). `v.to_dense`, the samplings, `retract` and `transport` give what they gave.
  - **The T3 of a tangent is the plain chain of its blocks**, `[[L, H], [0, R]]` over `[D; V]`, on both layers (`to_t3`, `to_ut3`, `tangent_to_ut3`, their forms on the legs of the point, `tv_to_t3`,
    `utv_to_ut3`; with `shared_data`, `[D; Ddot]` and the centers). It held powers of 2 that brought the blocks to comparable sizes, so a piece cut from it could not be joined to the T3 of a piece
    of the tangent: `concatenate([v.to_t3().segment(0, 2), v.segment(2, 4).to_t3()])` was a wrong tensor, with no error. Now they are the same chain. The closed values are the same. The retraction,
    which truncates this chain, does not need comparable sizes, since the T3-SVD is now accurate without them ("Fixed", below), and its results are the same.
  - **New: the T3 of a tangent and of a pushforward on the legs of the point**, the T3 to add to `x`: `T3Tangent.to_t3_fixed_environment`, `TuckerTensorTrain.pushforward_fixed_environment`, and on the
    uniform layer `ut3.tangent_to_ut3_fixed_environment`, `ut3.pushforward_fixed_environment`; in the backend `t3_fixed_environment`, `ut3_fixed_environment` and `ut3_fixed_environment_masks`, which take the two-block chain.
  - **The T3-SVD and the rank-adjustment sweep keep the padded widths** `n` and `r`, and the singular values have those lengths; only the masks say what the ranks are. So do the
    functions built on them: the frame of `ut3svd_orthogonal_representations`, the weights of `UT3Weights.from_ut3svd`, the start of a uniform fit.
  - **So do the orthogonalizations and the frame of a point.** `ut3.down_orthogonalize_tucker_cores`, `ut3.up_orthogonalize_tt_cores`, `ut3.orthogonal_representations` and
    `ut3.MANIFOLD.base_point` gave back the Tucker width `min(n, N)`, and the frame the up width `min(n, N, r r)`. They give back the widths of their input, with the slots past the new
    ranks not real. So a frame is stored at its point's widths, `nD = nU = n` and `rL = rR = r` (`ufv_frame_widths`); a manifold fit returns arrays of the widths of its start; the old
    block of `ut3.augmented_base_point` is `x.n` wide, and so is its new block unless `tucker_block=` says otherwise; and `ut3.norm` of a T3 whose modes have size 0 is 0, where it raised.
    The rule of the uniform layer: the widths a function returns are set by the widths it is given and by its arguments, and not by the numbers or the ranks. Only functions
    whose purpose it is change a width: `widened`, `narrowed`, the constructors and the converters.
  - **The widths of an augmented frame are given.** The new block of `UT3BasePoint.augmented` and `ufv_augmented_frame` is as wide as the old one, or as `tucker_block=` and `tt_block=` say, and an
    increase that does not fit raises; it was as wide as the largest increase. An alignment pass (`UT3Tangent.align_augmented`, `utv_align_augmented_frame`) keeps its input's widths, and a
    uniform `augmented_start` those of `x_old`.
- **A float, a boolean or a string where a signature says `int` raises `TypeError`**, in every function that checks its arguments with `match_types(f, locals())`; so do your own
  functions that call it. A float was accepted, and some functions read it as an integer (`x.direct_sum_stack(1.5)` summed axis 1). Numpy and jax integers, traced ones and
  one-axis integer arrays are accepted as before. A few functions raised `ValueError` for these (`newton_cg(switch_k=2.0)`, `ranks.oversampled_ranks(..., p=1.0)`).
  See `docs/type_patterns.md`, section 7.
- **Ranks are a sequence on the uniform layer too.** `UniformTuckerTensorTrain.randn` and `zeros`, `UT3Frame.random_orthogonal`, and the backend's `ut3_corewise_randn` and `ut3_zeros` took one
  integer for the ranks of all edges, and raise `TypeError` now: `randn((5, 6, 7), 2, 2)` is `randn((5, 6, 7), (2,) * 3, (2,) * 4)`. Rank caps still take one integer.
- **More of what a signature does not state is refused, mostly on the uniform layer.** The `concatenate` methods of `t3toolbox.uniform` take one tuple or list that is not nested, and no
  generator (`TypeError`). `ValueError`: arrays of one element that do not fit each other in `ut3_stack`, `ufv_stack`, `utv_stack_tangent_stack` and the stacking of masks, and masks there that are
  not bool; a closing vector of another width in `ut3_squash_tails_masks` and `ufv_squash_tails_masks`; left masks of another width in `utv_corewise_lift_transpose`; and, on both layers, a
  negative `curvature_damping` in an array, or one of a shape that is neither `()` nor `C`. `ut3.stack_tangents(())` raises `ValueError`, where it raised `TypeError`. More of the errors name the function that
  was called. Accepted now: a `range` as the `axis` of `sum_tangents`, and a plain number in `utv_scale` where there is no stack.
- `ufv_zero_point_frame` no longer asks for prefix masks: it builds its frame at whatever slots are real. `fv_zero_point_frame` takes a stack.
- **The joins of `t3toolbox.uniform` and of the uniform backend refuse pieces stored at different widths**, `ValueError`, where most of them padded the narrower ones: every `concatenate` method, of
  the arrays and of the masks, and `ufv_concatenate`, `ufv_concatenate_masks`, `utv_concatenate`. The arrays cannot tell whether the slots that only the wider piece stores are real. Widen the pieces
  first, for example `a.widened(n=5, r=4, N=7)` and `a_masks.widened(n=5, r=4)`. New for that: `widened` of a frame, a point, a tangent and a covector, with `nD=`, `nU=`, `rL=`, `rR=`, `N=`, and of
  `UT3FrameMasks`; in the backend `ufv_widened`, `utv_widened`, `ufv_widened_masks`; and `N=`, the padded mode size, in `UT3Supercores.widened` and `ut3_widened`. The pieces that `segment` cuts have
  one set of widths. The `concatenate` methods of `UniformTuckerTensorTrain`, `UT3Frame`, `UT3BasePoint`, `UT3Tangent` and `UT3Cotangent` pad as before.
- **Errors of the uniform layer name the function that was called, and the argument at fault**, where they named a private helper, another function or none: `ut3.zeros`, `ones` and `randn`; `segment` of
  every object; an index out of range and jets with no slots in the samplings of `t3toolbox.uniform`; `ut3.augmented_base_point`; `x + v` for a point and a vector of the space of cores; and in the
  backend the mode sizes given to `ut3_norm`, `ut3_inner`, the derivatives of the inner product and `utv_to_dense`, and the masks made from ranks. Two raise another type: a stack of no element, `ut3_stack(())` and its
  relatives, `ValueError` where it was `IndexError`; and a shape with no modes, `ut3.zeros(())`, `ValueError` where it was `TypeError`.
- **Every `load` reads the file that `save` writes under the same name, and needs the file to record its kind of object.** A name without `.npz` gets it added, always: a file or a folder
  of the bare name was read first. A file whose name has no ending is loaded by opening it. A file that records no kind of object, from an early version of the library, raises
  `ValueError`; `load_core_families(file)`, given no `kind`, still returns its arrays, from which the object can be made and saved again. A `.npz` file that the library did not write raises `ValueError` too.
- **`consistency_residual` of a base point is the plain error `max ||T - x||`**, where it was divided by `max(1, ||x||)`, and `is_consistent(rtol=None, atol=0.0)` asks `error <= atol + rtol * ||x||`.
  So wrong centers are seen however small the point is, also those of a start given to a fit. The backend's `fv_centers_consistency_residual` and `ufv_centers_consistency_residual` return the
  pair `(error, norm)`.
- **The uniform backend takes masks as data.** A function that takes masks takes them on the host, as before, where they are constants of a compiled program, or on jax, traced or not:
  then one program serves every set of ranks at one set of padded widths (`docs/uniform_backend_jit_recipe.md`). Traced masks raised. Checks that read the values of masks are not made on traced
  ones. What makes ragged cores still needs masks with values. In signatures a mask is tagged `bool`, where it was `HOST bool`.
- **`UT3Masks` and `UT3FrameMasks` are arguments of `jax.jit`**, their arrays data: `jax.jit(f)(x, masks)` for the supercores and masks of `t3toolbox.uniform`. From the enclosing scope, or with
  `static_argnums`, they are constants, as before. Masks given on jax stay there; numpy ones are copied.
- **`tangent_space_dimension` and `minimal_ranks` of a frame read all four families of its ranks.** At the frame of a T3 nothing changes. At a frame whose ranks are those of no T3's
  frame, `tangent_space_dimension` is the dimension of the span of the tangents, where it was that of a manifold the frame does not belong to (9 where it was 10, for
  down `(2, 2)`, up `(1, 2)`, left `(1, 2, 1)`, right `(1, 1, 1)` on shape `(3, 4)`), and `minimal_ranks` gives the ranks of the largest T3 that can be a base point there. With `sharing=` both
  raise `ValueError` at such a frame, a limitation. `T3Frame` and `t3toolbox.uniform`; the proof is in `docs/tangent_space_dimension.md`.
- **A uniform object of `t3toolbox.uniform` has at least one mode, and a stored width of 0 is allowed but not promised.** Two limitations. The classes, `UT3Masks` and `UT3FrameMasks`
  among them, refuse an object without modes with `ValueError`. At a stored width of 0 some functions work; the SVD sweeps and closing a boundary leg refuse it with a `ValueError` that
  says so. For results that are promised, store an edge of rank 0 at a width of 1 or more with no real slot. `narrowed` takes 0 where no real slot would be dropped.
- **`continuation_ranks` does not compare an edge with the boundary legs.** A leg never grows, but its condition number counted in the largest one, so a leg with a small component let stiff
  edges grow. With legs of size 1 nothing changes.
- **`T3Frame.random_orthogonal_like(frame)` keeps all the ranks of `frame`**, those of the up and the right cores too, where it gave the frame of a random T3 with some of them. Ranks that no
  orthonormal frame can have are lowered to `frame.orthonormal_ranks()`. `ut3.random_orthogonal_frame_like(frame, masks)` keeps the stored widths and the masks likewise. The same seed gives other
  numbers than before. The frame of a random T3 is `T3Frame.random_orthogonal`, as before.
- **`continuation_ranks`: an edge whose last singular value is zero is the worst edge**, as one where it is at rounding level was already. It was left out of the comparison, so a point just padded with
  zeros could get either of two proposals. Now every other edge below `kappa_guard` grows.
- **`continuation_ranks` has no `rtol` and `atol` any more**, on both layers. The ranks to grow from are the minimal ranks, what cores of these shapes can achieve, and the condition number of an edge is
  `sigma_1 / sigma_r` at that rank. A small `sigma_r` says that the edge is badly conditioned and the others should grow; a tolerance that cut it away hid that.
- **The rank caps of a T3-SVD are keyword-only, and `max_tucker_ranks` comes before `max_tt_ranks`**, as in the rest of the library: `TuckerTensorTrain.t3svd` and `.share`, `t3svd` of
  `t3toolbox.uniform`, and in the backend `t3svd`, `t3_share_tucker_factors` and `ut3svd`. The options after the caps (`rtol`, `atol`, `assume_orthogonal`, `sharing`) are keyword-only with them.
  The functions had the caps in different orders, so a call with caps by position could swap them; it raises `TypeError` now.
- **The raw uniform backend: functions of a uniform T3 without its masks.** `ut3_reverse`, `ut3_segment`, `ut3_concatenate`, `ut3_widened`, `ut3_stack` and `ut3_unstack` take
  and return `cores = (tucker_supercore, tt_supercore)`, in which every slot of the Tucker and TT edges is real, where they took and returned the whole `.data` (`ut3_unstack` returns a tree of
  such pairs, and `ut3_stack` takes one). **A function that reads the mode sizes takes `shape`, static integers, as an argument of its own**, after the arrays: `ut3_norm(cores, shape)`, one `shape`
  for all its operands. The others do not take it, so the `shape` of a reversal, `shape[::-1]`, or of a segment, `shape[start:stop]`, is the caller's. What they do to the masks is a function of its own in
  `ut3_masking`, on `(tucker_edge_mask, tt_edge_mask)`: `ut3_reverse_masks`, `ut3_segment_masks`, `ut3_concatenate_masks`, `ut3_widened_masks`, `ut3_stack_masks`,
  `ut3_unstack_masks`. For raw data `x`, in place of `ut3_reverse(x)`:

  ```python
  x_reversed = (*ut3_operations.ut3_reverse(x[:2]), x[2][::-1], ut3_masking.ut3_reverse_masks(x[3]))
  x_wide = (*ut3_operations.ut3_widened(x[:2], n=8), x[2], ut3_masking.ut3_widened_masks(x[3], n=8))
  ```

  `ut3_apply_masks(x)` is now `ut3_apply_masks(x[:2], x[2], x[3])`, and returns the two supercores.

  **The functions that need the masks take `cores, shape, masks`, each where it is used, and return only what they make**: `ut3svd` returns `cores, masks, ss_tucker, ss_tt`;
  `ut3_rank_adjustment_sweep`, `ut3_down_orthogonalize_tucker_cores`, `ut3_up_orthogonalize_tt_cores`, `ut3_left_orthogonalize_tt_cores`, `ut3_right_orthogonalize_tt_cores` and `ut3_narrowed`,
  which takes no `shape`, return `cores, masks`; `ut3_tie_tucker_factors` returns the cores. So do `ut3_to_t3`, `ut3_orthogonality_residual`, `ut3_sharing_residual` and
  `ut3_tucker_factors_shared` take them. `ut3_pushforward` takes the cores and the directions alone; its masks are `ut3_masking.ut3_pushforward_masks(masks, K)`,
  new, with `K` the stack of directions:

  ```python
  y, y_masks, ss_tucker, ss_tt = ut3_svd.ut3svd(x[:2], x[2], x[3], max_tt_ranks=3)                # was (y, ss_tucker, ss_tt) = ut3svd(x, max_tt_ranks=3)
  ```

  The T3 of a tangent likewise. `utv_to_ut3(frame, coordinates)` takes the frame's four supercores and the coordinates, masks nothing, and returns the
  cores; its masks are `utv_to_ut3_masks(frame_masks, K, groups)`, new, with `K` the stack of the coordinates over the frame's, and `groups` those of
  `shared_data` where there is one. The end masks say which block a leg is in, so apply the masks before closing with ones, or close with `utv_to_ut3_boundaries`.
  `utv_retract(frame, centers, coordinates, shape, frame_masks)` returns `cores, masks`.

  The functions that read a frame take `frame`, its four supercores `(D, U, L, R)`, then what stands at it, then `shape` and `frame_masks`, each where it is used, in place of one tuple of six:

  | Function | Now |
  |---|---|
  | `ufv_apply_frame_masks`, `ut3frame_to_t3frame`, `ufv_frame_orthogonality_residual` | `(frame, shape, frame_masks)` |
  | `utv_orthogonal_gauge_projection`, `utv_oblique_gauge_projection`, `utv_gauge_residual`, `ut3tangent_to_t3tangent` | `(frame, coordinates, shape, frame_masks, ...)` |
  | `ufv_centers_consistency_residual`, `ufv_lift_factors`, `ufv_tied_lift_factors`, `sharing.ufv_shared_frame_data` | `(frame, centers, shape, frame_masks, ...)` |
  | `utv_project_ut3_onto_tangent_space` | `(frame, x, shape, frame_masks, x_masks, ...)`, `x` the two supercores |
  | `utv_corewise_lift`, `utv_corewise_lift_transpose` | `(coordinates, lift_factors, shape, frame_masks)`, `(core_directions, lift_factors, shape, frame_masks)`: they never read the frame |
  | `ufv_coordinate_shapes`, `utv_unstack_tangent_stack` | `(frame)`, `(frame, coordinates)`: neither shape nor masks |

  The functions that make a frame or a uniform T3 return the same parts, each where the function makes it: a mode shape or masks that come out as they went in are not returned.

  | Function | Now |
  |---|---|
  | `ut3_orthogonal_representations` | `(cores, shape, masks)` -> `frame, frame_masks, centers` |
  | `ut3_corewise_frame` | `(cores)` -> `frame`; new: `ut3_corewise_frame_masks(masks)` |
  | `ufv_zero_point_frame` | `(frame, shape, frame_masks, ...)` -> `frame` |
  | `t3_to_ut3`, `ut3_load` | -> `cores, shape, masks` |
  | `t3frame_to_ut3frame`, `t3tangent_to_ut3tangent` | -> `frame, shape, frame_masks`; -> `frame, coordinates, shape, frame_masks` |
  | `ut3_zeros`, `ut3_ones`, `ut3_corewise_randn` | -> `cores, masks` |
  | `ut3_save`, `ufv_save`; `ufv_load` | `(file, cores, shape, masks)`, `(file, supercores, shape, frame_masks, ...)`; -> `supercores, shape, frame_masks` |
  | `ut3_corewise_from_t3` | `(cores, directions, shape, masks)` |
  | `ufv_frame_reverse`, `ufv_segment`, `ufv_squash_tails`, `ufv_concatenate`, `ufv_stack`, `ufv_unstack`; `utv_segment`, `utv_squash_tails`, `utv_concatenate`, `utv_stack_frame_stack`, `utv_unstack_frame_stack` | the supercores alone; the masks by the new `ufv_masking.ufv_frame_reverse_masks`, `ufv_segment_masks`, `ufv_squash_tails_masks`, `ufv_concatenate_masks`, `ufv_stack_masks`, `ufv_unstack_masks`. `ufv_squash_tails` and `utv_squash_tails` sum every slot of a leg they close: mask first |
  | `ufv_empty_frame` | -> `frame, frame_masks` |
  | `ufv_augmented_frame` | `(old_frame, shape, old_frame_masks, tucker_ranks, tt_ranks, ...)` -> `frame, frame_masks, split` |
  | `ufv_augmented_centers` | `(old_centers, frame, shape, old_masks, frame_masks)` |
  | `utv_align_augmented_frame` | `(frame, coordinates, shape, frame_masks, split, ...)` -> `frame, frame_masks, movement` |
  | `ufv_compact_frame` | `(frame, shape, frame_masks, level_widths)` -> `frame, frame_masks` |
  | `ufv_aligned_augmented_frame` | `(old_frame, shape, old_frame_masks, tucker_ranks, tt_ranks, hint, project, level_widths, ...)` -> `frame, frame_masks, movements`, with `project(frame, hint, shape, frame_masks)` |
  | `ufv_unstack_axes`, `ufv_stack_axes`, `ufv_leaf_structure` | removed: `stacking.unstack(frame, axes)`, `stacking.stack(tree, axes)` |

  `ut3_concatenate` no longer pads the pieces to one width: widen them first, supercores and masks. Seams whose real slots differ are refused by `ut3_concatenate_masks`. The
  methods of `UniformTuckerTensorTrain` and of the corewise vectors are as before.

  The uniform sampling functions take the two supercores alone: `ut3_entries`, `ut3_apply`, `ut3_probe`, their `_corewise_tangent`, `_corewise_transpose` and `_corewise_hessian`, `ut3_full_sum`, and
  `ut3_unscale_modes`; and `utv_entries`, `utv_apply`, `utv_probe` and their transposes, on a frame's four supercores. They mask nothing. For raw data `x`, mask on the way in, a
  direction too, and mask what is shaped like the cores on the way out:

  ```python
  shape = x[2]
  cores = ut3_masking.ut3_apply_masks(x[:2], shape, x[3])
  z = ut3_sampling.ut3_apply(cores, ww)                                                           # was ut3_apply(x, ww)
  g = ut3_masking.ut3_apply_masks(ut3_sampling.ut3_apply_corewise_transpose(cores, ww, c), shape, x[3])
  ```

  For a frame, `ufv_masking.ufv_apply_frame_masks` and `ufv_apply_coordinates_masks`. An entries index is read by the padded width `N`: `sampling_variables.uniform_index(index, shape)`, new,
  first counts its negative coordinates from the real mode sizes and checks its range. The sampling methods of the frontend are as before.

  And so the engine: at a uniform frame `sampling_variables` and `computed_names`, and `frame_form`, `frame_shape`, `frame_stack_shape`, `frame_padded_width`, take
  `(D, U, L, R)`, or `(B, G)` for a corewise point, without `shape` and masks. The caller masks: the frame, the centers, the directions and a probe's `y` and full weight on the way in, `g`, `JtJp` and
  `Kp` on the way out. `fit_variables` does this for the frame with its masks, as before. A change of ranks at the same padded widths no longer compiles the engine's program again, and a frame
  whose right width is larger than its left runs, where it was refused if its real slots at bond `d` did not fit in the left width. `frame_shape` of supercores is `(N, ..., N)`.
  `ufv_point_cores` takes the four supercores and returns two; its masks are `ufv_masking.ufv_point_cores_masks(masks)`, of the frame's four.

  `ut3_to_dense`, `ut3_direct_sum`, `ut3_direct_sum_stack` and `ut3_corewise_add` take `cores` too, `ut3_to_dense` with `shape`, and a direction is a pair `(dB, dG)`.
  For raw data `x`, mask first:

  ```python
  X = ut3_conversions.ut3_to_dense(ut3_masking.ut3_apply_masks(x[:2], x[2], x[3]), x[2])              # was ut3_to_dense(x)
  ```

  The masks of the other three are `ut3_masking.ut3_direct_sum_masks`, `ut3_direct_sum_stack_masks`, and `ut3_corewise_add_masks(masks, K)` with `K` the stack of directions.
  `ut3_direct_sum` no longer pads the two to one mode width `N`; pack them with one `N`. `to_dense`, `direct_sum` and `direct_sum_stack` of `UniformTuckerTensorTrain` are as before.

  And `ut3_norm`, `ut3_inner`, `ut3_inner_product`, `ut3_norm_orthogonalized`, `ut3_scale`, `ut3_even_out` and `ut3_squash_tails`. The masks of `ut3_squash_tails` are
  `ut3_masking.ut3_squash_tails_masks`, new; `ut3_scale` and `ut3_even_out` do not change them. For raw data `x`, `y`:

  ```python
  cores, cores_y = (ut3_masking.ut3_apply_masks(z[:2], z[2], z[3]) for z in (x, y))
  s = (*ut3_operations.ut3_squash_tails(cores), x[2], ut3_masking.ut3_squash_tails_masks(x[3]))   # was ut3_squash_tails(x)
  ut3_linalg.ut3_inner(cores, cores_y, x[2])                                                      # was ut3_inner(x, y)
  ```

  The two operands of an inner product have one `shape`, stored at one width `N`, and need one TT width `r` where a leg is `'open'`. **With an `'open'` leg nothing compares the real slots of the two legs
  any more**: call `ut3_masking.ut3_require_same_slots`, now public, first; legs that do not fit are otherwise summed over the slots real in both, with no error.
  A gradient of `ut3_norm` or `ut3_inner` with respect to the supercores is not zero at all slots that are not real: mask it, or differentiate through the masking.
  `ut3_zipper_boundary` takes the stack and the two widths in place of the two end masks. The methods of `UniformTuckerTensorTrain` are as before, their refusals included.

  And the derivatives of the inner product in the cores: `ut3_inner_product_corewise_transpose`, `ut3_precompute_inner_product_sweep`, `ut3_inner_product_corewise_hessian` and
  `ut3_inner_product_corewise_hessian_from_sweep`. Mask `z`, `theta`, and a direction with the masks of `theta`; and mask the result with the masks of `theta`, for it is not zero at slots that
  are not real. An `'open'` leg is as for `ut3_inner`. The sweep is the five arrays of the ragged `t3_precompute_inner_product_sweep` alone, no longer the supercores beside them.

  ```python
  mask, shape = ut3_masking.ut3_apply_masks, theta[2]
  direction = mask(directions, shape, theta[3])
  K = ut3_linalg.ut3_inner_product_corewise_hessian(mask(z[:2], shape, z[3]), mask(theta[:2], shape, theta[3]), direction, shape)
  dB, dG = mask(K, shape, theta[3])                                                               # was ut3_inner_product_corewise_hessian(z, theta, directions)
  ```
- **A full weight has no sample axes.** It is one number per measured number of one sample, the same for every sample: `F + C + (N_i,)` for a probe, `F + C` for an
  apply, `C` for entries, in the batches, `sampling_variables` and the data metrics. Weights that differ from sample to sample are removed: rescale the sample instead,
  for an apply one of its vectors and its data by `s`, for a probe with `d >= 2` every vector by `s^(1/(d-1))` and its data by `s`
  (`docs/fitting_and_optimization.md` §4.6). A weight written with axes of 1 for the samples loses them.
- **The sampling functions take `incoming_left=` and `incoming_right=`** in place of `left_boundary=` and `right_boundary=`: `entries`, `apply`, `probe`,
  their transposes and Hessians, on both layers, and `sampling_variables`. `to_dense`, `norm` and the others keep the old names. Besides `'ones'`,
  `'open'` and a vector, each takes a `BoundaryMessage`: its `plain`, `dot`, `tilde` and `tilde_dot` parts, as a neighbouring piece sends it. So a piece of a
  chain can be sampled and differentiated inside a network that moves too (`docs/boundary_legs.md`, "Pieces that exchange messages"). With a leg of the
  chain open, a part of a message at the other end may have an axis for the slots of that leg, after the samples: `F + W + (r_open,) + [K] + C + (r,)`.
- **`inner` takes a matrix at a boundary leg**, a row for each index of the first operand's leg and a column for each of the second's, in place of one vector for both:
  `x.inner(y, left_boundary=a)` is now `x.inner(y, left_boundary=np.outer(a, a))`. The same in `t3_inner_product`, `ut3_inner`, and the inner product's corewise
  transpose, sweep and Hessian. `'ones'` and `'open'` are unchanged.
- **`use_orthogonalization` is keyword-only in `inner` and `norm`**, and in `t3_inner_product`, `t3_norm`, `ut3_inner` and `ut3_norm`; the boundary arguments come before it, as in
  `to_dense`: `x.inner(y, 'open', 'open')`, where the first `'open'` was read as the flag and one leg was closed without a word. `x.norm(False)` is
  `x.norm(use_orthogonalization=False)`.
- **A sampling chain has one entry per site.** `mu[i]` is what arrives at site `i` from the left and `nu[i]` what arrives from the right,
  in every basis and grade; so `nu[i]` is the old `nu[i+1]`, and the old `mu[d]` and `nu[0]` are no entries. What a piece of a chain sends to its
  neighbours is asked of `sampling_variables` as `'outgoing_right'` and `'outgoing_left'`, each a `BoundaryMessage`,
  whose parts that do not move in the call are `None`.
- **Sums of ragged T3s share their boundary legs.** `x + y`, `x - y` and `sum_stack` keep the sizes of the legs, which must agree;
  the inner ranks add as before. Legs of size 1 stay 1, where they became 2 and had to be squashed. The sum that joins the legs, for adding a
  chain piece by piece, is `direct_sum` (`t3_direct_sum`, `ut3_direct_sum`). `from_canonical` returns legs of size 1.
- **`x + 1.5` refuses boundary legs wider than 1**, where the number depends on what stands beyond them. `t3_plus_scalar` takes `left_boundary` and `right_boundary`.
- **A function that returns a T3 or a frame keeps the boundary legs, and has no `left_boundary` or `right_boundary`.** `t3svd`, `rank_adjustment_sweep`, `share`,
  `t3_orthogonal_representations`, `t3svd_orthogonal_representations` and `base_point` closed a wide leg with ones by default. Only `squash_tails` closes a leg:
  `x.t3svd(left_boundary=a, right_boundary=b)` is `x.squash_tails(a, b).t3svd()`. Nothing changes where both legs have size 1. The same holds of the backend.
- **The geometry has no boundary arguments**: `inner`, `norm`, `riesz`, `transport`, `randn`, `project_tied`, a tangent's `gauged`, `is_gauged`, `gauge_residual`, `normalized`
  and `allclose`, a cotangent's `pair` and `allclose`. The metric is that of the tensors with their legs, on legs of any size, where the default raised. A T3 projected with
  `project_ambient`, or a tangent moved with `transport`, needs legs of the sizes of the frame's; a wide one was closed with ones. `project_ambient` of a *dense* tensor
  keeps the arguments, and takes a closing vector: the result represents `v -> <v closed, z>`.
- **The ranks count the legs**: `minimal_ranks`, `has_minimal_ranks`, `oversampled_ranks`, `continuation_ranks`, `manifold_dim` and the frame's methods have no boundary arguments.
  A boundary leg keeps its size, also where a rank inside is 0: `(1, 0, 0, 1)`, which was `(1, 0, 0, 0)`.
- **`left_svd_tt_core` at the last core and `right_svd_tt_core` at the first raise `ValueError`.** They truncated the core before closing it.
- **An open leg is written `'open'`**, not `None`: `x.to_dense('open', 'open')`, `x.apply(ww, left_boundary='open')`. `None` is refused.
- **`x - y` evens out the scale of its operands' cores first**, by powers of 2, so that `(x - y).norm()` is accurate for two forms of nearly
  one tensor; in single precision it could be wrong by a tenth of the norm at 7 modes.
- **A tangent's `to_dense` takes one closing vector, or one per base point**, `(r,)` or `C + (r,)`, on both layers. One per tangent, `K + C + (r,)`, is refused: the
  tangents at a point share its environment. For one each, keep the leg `'open'` and contract it.
- **A boundary vector in sampling is one vector or has every stack axis**, `(r,)` or `W + C + (r,)`. `C + (r,)`, one for each
  stack element, is refused: one vector per sample was read as that, without a word, when there were as many samples as elements. Repeat it over the samples:
  `np.broadcast_to(a, W + a.shape)`.
- **Edge weights are experimental, and have moved** to `t3toolbox.experimental.weights`: `T3Weights`, `T3FrameWeights`, their uniform twins, and
  `t3_absorb_weights`, `t3_weighted_norm`, `t3_weighted_inner` with theirs. They are no longer at the top level. The raw functions are in
  `t3toolbox.experimental.weights_backend`. On tangents, `v.weighted_norm(W)`, `v.weighted_inner(w, W)` and `v.absorb_weights(W)` are the functions `weighted_norm(v, W)`,
  `weighted_inner(v, w, W)` and `absorb_weights(v, W)`. An experimental module is tested and documented like the rest; its interface may change in any release.
- **`t3svd_orthogonal_representations` returns the singular values as arrays**, `(point, ss_tucker, ss_tt)` as `t3svd` does, and not as weights: `T3Weights(ss_tucker, ss_tt)`.
- **`ufv_unstack` and `ufv_stack` have no `n_supercores`**: a frame has four stores.
- **Boundary legs are not closed unasked.** `T3Frame.random_orthogonal` and its uniform twin return the end ranks they were asked for,
  where they returned 1. `consistency_residual` and `is_consistent` of a base point compare the tensors with their legs open: a point whose
  centers agreed only once a leg was summed was called consistent. `T3BasePoint.padded` and its uniform twin refuse a point with a wide leg,
  which they closed with ones: call `squash_tails` first. Nothing changes where both legs have size 1.
- **Refused, where the answer was wrong or meaningless**: `UT3Frame.stack` and `UT3BasePoint.stack` of different mode sizes; stacking
  anything but base points with `T3BasePoint.stack`; an axis of `T3Tangent.sum_tangents` outside the tangents' stack; `v * s` with an array `s`
  (also of shape `(1,)`); part of an index, or one in the padding, in `T3Tangent.unit`; pieces of `ufv_concatenate` that are not frames.
- **"Padded" frames and points are "augmented" ones**: `T3BasePoint.padded` is `T3BasePoint.augmented`, `fv_aligned_padded_frame` is
  `fv_aligned_augmented_frame`, `T3Tangent.align_padded` is `T3Tangent.align_augmented`, `at_padded_frame` is `at_augmented_frame`, `fitting.padded_start` is
  `fitting.augmented_start`, the backend modules `padded_frames` and `uniform_padded_frames` are `augmented_frames` and `uniform_augmented_frames`, and so on for their
  functions. An orthonormal frame is augmented by new directions; "padded" is left to zeros in arrays.
- **`T3BasePoint.augmented` keeps the point's ranks.** It reduced a point of more rank than its tensor needs, without saying so, and a step of the alignment given
  the point's own ranks then returned a frame that was not orthonormal. The point's own frame now stands in the leading slots, whatever its
  ranks; target ranks below them are refused. The alignment takes a frame of any ranks. Target ranks that no manifold has are lowered to the
  nearest, but not below the point's own, with a warning (`ranks.manifold_ranks`): there are none such for a rank at a short end of the chain.
- **A truncated product keeps wide boundary legs.** `t3m` with a truncation closed them with ones; `'form_then_round'` and `'inplace_fused'`
  now keep them, multiplied and never truncated, as `*` does. `'swap'` refuses them. For the old result, `squash_tails` both operands first.
- **The tolerance of a check follows the precision of the numbers**, not whether they are numpy or jax arrays: `1e-5` if an array is in single
  precision, else `1e-9`. A numpy T3 in float32 was refused by every check on its own frame. `rtol_numpy` and `rtol_jax` of `safety.safe`,
  `set_default_safety` and `SafetyTolerances` are `rtol_double` and `rtol_single`, and the `DEFAULT_RTOL_` constants likewise. Jax arrays in
  float64 are now checked at `1e-9`.
- **The zero tensor rounded with `rtol > 0` has rank 1.** It kept all its ranks.
- **`corewise_add`, `corewise_sub`, `corewise_dot` and `corewise_stack_dot` refuse leaves of different shapes**, which numpy repeated.
- **`ut3_svd.ut3svd_supercores` is private**: use `ut3svd`, which takes the masks and the rank caps and gives everything the sweep computes. It keeps the boundary legs open;
  `squash_tails_first` is gone, so squash them first to close them.
- **The engine refuses a uniform frame whose stores and masks have different padded widths.** A width of 1 was repeated and gave wrong numbers.
- **Rank caps and padded widths of the uniform layer**: a cap array has the stack's shape or is one number, and masks for a rank above the padded width
  are refused, where they were cut.
- **Ranks, caps and axes that are out of bounds are refused**, with a `ValueError`: a negative rank in `ut3_make_masks` and `ufv_make_frame_masks`, and a negative cap of the T3-SVD
  and the truncated products, on both layers, which were read as 0; an axis of the stack given twice in `sum_stack` and `direct_sum_stack`, `(0, 0)`, which was summed once.
  A traced rank or cap is not checked. A float array of ranks is refused.
- **The optimizers and the local model refuse a point with a boundary leg wider than 1**, as do the backend's `base_point` of the manifold, `ragged_minimal`,
  `uniform_minimal`, `augmented_start` and `point_objective`. On a manifold they closed it with ones; on the corewise geometry they compared
  with the data as if it were closed. Call `squash_tails` first.
- **The checkers' default tolerance follows the precision**: `is_orthogonal`, `is_left_orthogonal`, `is_right_orthogonal`, `is_gauged`, `is_consistent`,
  `has_numerically_minimal_ranks`, `has_shared_tucker_factors` and `has_shared_tucker_weights` use `1e-5` in single precision, where they used `1e-9`.
- **A companion of shared factors (`shared_data=`) made for other sharing groups or, in safe mode, at another base point is refused.** It gave wrong numbers.
- **A corewise vector times an array is refused**, as for the other vectors, and `array * v` for all of them.
- **Shared factors on raw data**: the companion of one frame beside a stack of frames, and modes of a sharing group with different ranks or with
  their real slots in different places, are refused in `fv_shared_frame_data`, `fv_share_tucker_coordinates_corewise`, their uniform twins and
  the functions that take the companion. They gave wrong numbers.
- **One thing for a whole stack is asked for.** One set of weights for a stack of T3s (`t3_absorb_weights`, `t3_weighted_norm`,
  `t3_weighted_inner` and their uniform twins) and one tensor projected at a stack of frames (`project_ambient`) have an axis of size 1 where
  it is repeated: `T3Weights.stack((w,))`, `TuckerTensorTrain.stack((z,))`. With no stack at all they were repeated unasked in some of these functions
  and refused in others; now all refuse it.
- **More that does not fit is refused**: trees of uneven branches in `stacking.stack`, which dropped entries, and trees of different structure in
  `corewise_map`; a uniform stack of different mode sizes; coordinates that do not fit their frame in `utv_concatenate` and
  `utv_stack_frame_stack`; tied modes with different real slots in `utv_retract`, which gave a wrong tensor.
- **The two tangents of `fv_weighted_inner` have one stack.** The second could have a trailing part of the first's.
- **`t3_kronecker_weights` and `fv_kronecker_weights` take two weights with one stack.** One with no stack beside one with a stack is
  refused; the uniform function gave wrong numbers for it.

- **`TuckerTensorTrain.__mul__` has no `use_jax` argument.** It was not read.
- **`t3svd(assume_orthogonal=True)` checks its input in safe mode.** Both `TuckerTensorTrain.t3svd` and
  `UniformTuckerTensorTrain.t3svd` raise a `ValueError` on an input that is not right-orthogonal, where the truncation
  was silently worse. Leave the argument out, or run in unsafe mode.
- **`t3_orthogonal_representations(already_left_orthogonal=True)` checks its input in safe mode**, and so does
  `ut3_orthogonal_representations`: a `ValueError` on an input that is not left-orthogonal, where the frame returned was
  not orthonormal.
- **A regularizer is a `Regularizer`.** `local_model`, `point_objective` and the optimizers refuse any other object with a
  `TypeError`; an object with the same methods was accepted before, and a wrong one failed inside the run. Subclass
  `Regularizer` to write your own.
- **A batch is one of three classes, and checks itself.** `LeastSquaresBatch(kind, order, sample, y, ...)` is replaced,
  in `t3toolbox.fitting` and in `t3toolbox.backend.optimization.fitting`, by `ProbeBatch(order, sample, y, ...)`,
  `ApplyBatch(order, sample, y, ...)` and `EntriesBatch(sample, y, ...)`, whose fields state their types. A batch whose
  sample, data and weights do not fit together is refused when it is made; `local_model`, `padded_start` and the
  optimizers check it against the point. A batch needs its sample (it could be made without one, for its
  `data_metric` or to pack data alone: use the `*_data_metric` functions and `PackedVectors.pack`). Removed: the method
  `check` of both batches, and `check_vectors`, `check_index`, `check_probe_data`, `check_apply_data`,
  `check_entries_data`, `check_probe_full_weight`, `check_apply_full_weight` and `check_entries_full_weight` of
  `backend.sampling.packing`. To check arrays on their own, state their types to `match_types`.
- **The weight checkers and `check_mode_scales` are removed; the functions they guarded refuse a misfit.**
  `t3_weights_consistent`, `fv_weights_consistent`, `ut3_weights_consistent`, `ufv_weights_consistent` and the
  `is_consistent_with` methods of `T3Weights`, `T3FrameWeights`, `UT3Weights` and `UT3FrameWeights` are gone: the
  absorb functions and the weighted norms and inner products raise `ValueError` on weights that do not fit, naming
  them. On the uniform layer the absorptions compare the weights' masks with those they are absorbed into, which the
  padded shapes do not show and which only the frontend checked before: `ut3_absorb_weights` against the train's
  masks, and `ufv_absorb_weights(coordinates, masks, weights)` against the masks the coordinates are read through,
  a new argument. Weights at another train's masks were absorbed silently before, zeroing real slots. `check_mode_scales`
  is gone: `probe_rescale_modes`, `apply_rescale_modes` and `t3_unscale_modes` state one scale per coordinate and
  refuse a scale of another length, 1 included, which they broadcast over its mode before.
  `fitting.probe_rescale_modes` and `fitting.apply_rescale_modes` are now these backend functions, re-exported.
- **`shared(geometry, sharing)` parses its labels**: an ordered sequence of `d` hashable labels. A set or a generator
  is refused with a `TypeError`, where a set was stored in an arbitrary order.
- **The padded start is one function, called before `newton_cg`.** A fit continued at higher ranks is two calls:
  `start, movements, seconds = fitting.padded_start(geometry, batch, x_old, tucker_ranks, tt_ranks)`, then
  `newton_cg(..., start.to_t3(), start_base_point=start)` (uniform: `start.to_ut3()`). `padded_start` takes the old
  point and the target ranks, aligns with the misfit gradient and returns the start as a base point, the movement of
  each pass and the seconds of the whole call; its backend form is `backend.optimization.fitting.padded_start(batch,
  x_old, tucker_ranks, tt_ranks, sharing=...)`. Removed: `newton_cg`'s `padded_from` and its six `padded_*`
  options; `g0_reference='cone'` and its six `cone_*` options on `newton_cg` and `gradient_descent` (the cone
  reference is the gradient norm at `padded_start` from the zero tensor, passed as `g0norm_newton`, or as
  `gradient_descent`'s new `g0norm`; `docs/aligned_padded_frame.md` has the recipe); the geometry members
  `aligned_padded_frame` and `with_frame`; `backend.optimization.optimizers.padded_start`; the stats keys
  `start_base_point`, `start_movements` and `cone_movements`; and `newton_cg(timing=True)`'s `alignment`, `alignment_compile`, `alignment_passes` and
  `reference_passes` (the per-pass seconds are gone; `padded_start` reports its total).
- **The aligned padded frame's loops take no stack, and their frontend twins take a frame.** `fv_aligned_padded_frame`
  and `ufv_aligned_padded_frame` stop on a tolerance, so each element of a stack would need its own number of passes:
  they refuse a stack (align the elements one at a time), and their movements are one per pass run (floats on the
  ragged layer, a `(passes,)` array on the uniform one, where it was a NaN-padded `(max_passes,)+C` record). The
  frontend `tangent_vectors.fv_aligned_padded_frame` and `uniform_tangent_vectors.ufv_aligned_padded_frame` have the
  backend's signature with frontend objects: the old frame (`T3Frame`, `UT3Frame`) in, the aligned frame out, and
  `project(frame, hint)` a tangent at a frontend frame (`MANIFOLD.project_ambient` for a T3 or a dense hint; the
  default projection by the hint's class is gone); the uniform twin takes `level_widths`. The old point at the
  aligned frame is the new `old.at_padded_frame(frame)` (`T3BasePoint`, `UT3BasePoint`), its centers zero-padded. The
  single pass and the hint-free start keep their stack.
- **An array is given as an array.** A nested list or tuple of numbers is refused, with a `TypeError` naming the
  argument, wherever one array is due: a member of an entries index (`x.entries([[3, 0], [1, 2], [2, 1]])`, a
  `LeastSquaresBatch` index, `pack_index`, `check_index`, `index_to_one_hot`, the engine), the drawn indices of
  `LeastSquaresBatch.take`, and the matrices of `truncated_svd`, `left_svd_pair`, `up_svd_pair`, `down_svd_pair`,
  `pad_safe_svd`, `damped_pseudo_inverse`, `filtered_reciprocal`, `pinned_completion`, `pinned_leading_columns`
  and `pad_safe_pinned_completion`. A member of an index may still be a Python integer (one entry), and the
  index itself a tuple or a list. The masks of a uniform frame given to the sampling engine are numpy boolean
  arrays, as everywhere else (float 0/1 masks are refused). The corewise `curvature_precompute` takes a gradient (it
  no longer takes `None`).

- **`packing.form_of` returns `'uniform'` for one array**, where it returned `'packed'`: the word of the parser
  (`s['form']`) and of the uniform layer. Messages that name a per-mode object's form say "uniform" too
  (`got one array (uniform)`), and the `repr` of a packed `LeastSquaresBatch` reads `uniform`. `PackedVectors`,
  `pack_vectors`, `unpack_vectors` and the module `packing` keep their names.
- **The sampling layer's supporting functions parse their arguments**: `pack_vectors`, `unpack_vectors`,
  `pack_index`, `unpack_index`, the checkers `check_vectors`, `check_index`, `check_*_data`, `check_*_full_weight`
  (`backend/sampling/packing.py`), the data metrics, the flips, the dual-jet and derivative converters,
  `prepare_*_derivative_data`, `affine_jet`, `index_to_one_hot` (`jets.py`), the block norms, the rescalings,
  `t3_unscale_modes`, `ut3_unscale_modes` and `check_mode_scales` (`data_preparation.py`), and the class
  `PackedVectors`, whose fields state their types. A refusal names the function and the argument; where the
  old message told the user what to do (unpack a packed array, call the probe twin, check the sample first, pass
  `tuple(index)`, is the jet shape right?), a note under it still does. The data checkers read the sample (or the
  index) and `stack_shape` before the data, so a `y` or a full weight with the wrong number of axes is the one
  refused. Newly accepted: mode sizes and stack shapes as any sequence of integers (a numpy or concrete jax integer
  array, a `range`). Newly refused, each a mistake: a negative or non-integer size; the arrays of one per-mode
  object with different stacks (`affine_jet`'s `ww`, the probe converters and metrics); a member of a per-mode
  object given as a list where an array is due; validation data of other widths than the data
  (`prepare_probe_derivative_data`); a sample and its data with different numbers of modes or widths in the
  rescalings; a scale with more than one axis. `unpack_index` of a 0-d array is a `TypeError` (it was a
  `ValueError`).
- **The typed sampling functions and the frontend's sampling methods parse their arguments**: `t3_probe`, `tv_probe`
  and their transposes, tangents and Hessians, `dense_probe`, and the same of the apply and entries kinds
  (`backend/sampling/probing.py`, `apply.py`, `entries.py`), their uniform twins (`ut3_sampling.py`,
  `utv_sampling.py`), and the `probe*`, `apply*`, `entries*` methods of `TuckerTensorTrain`,
  `UniformTuckerTensorTrain`, `T3Frame`, `T3Tangent`, `UT3Frame` and `UT3Tangent`. A refusal starts with the
  function or the method the user called (`TuckerTensorTrain.probe: ww[2] and self.tucker_cores[2] disagree on
  N[2].`), where it started with `check_vectors`, `check_index` or `sampling_variables`; a note under it keeps what
  the old message told the user to do (call the twin of the other layer, convert a point or a frame whole, pass
  `tuple(index)`, unpack or pack the sample with the widths named, `PackedVectors.pack(ww, N=...)`). The order of
  the checks follows the parse: the jet shape is read first (it gives the jet axes), then the objects of a class
  (a uniform Hessian refuses malformed directions before an apply or entries `c` of the wrong form), then the
  arrays. Some refusals change their exception: a boundary string other than `'ones'` is a `TypeError` (it was a
  `ValueError`), as is a 0-d array given as a uniform index. Newly refused, each a mistake: an ambient transpose
  given input vectors or a `c` whose sample stacks differ by mode, or of another number of modes, where they were
  broadcast or truncated by `zip`; a `c` or a dense tensor given as a Python list of numbers where one array is due
  (`t3_apply_ambient_transpose`, `t3_entries_ambient_transpose`, `dense_entries`), as everywhere else the parser
  reads an array. The spaces of an entries measurement and of its `c` are written `Y*` and `Y` (they were `ℝ`).
- **The two examples `fit_hilbert_from_apply_derivatives.py` and its `_flat` twin pass the residual through the
  data metric** before the transpose (`apply_data_metric` with the Taylor block weight `t!/s_t` of the fit), where
  they passed the residual itself, an element of `Y*` where one of `Y` is due. The gradient is the same up to
  rounding (5e-16 relative); MC-SGD's stopping rule amplifies that rounding, so the printed tables change from the
  third rank level on.
- **The dense reference states its types in annotations** (`backend/reference/sampling_definitions.py`), as the
  rest of the library does: every variable's signature says its shapes in a `Spec`, and the docs page of the module
  shows them. It imports `Spec` for that and calls no parser: its independence test allows that one name, in
  annotations only. Eight statements its signature comments had made were false and are corrected, the largest:
  every variable's return now states the open boundary legs it carries; `y` is one array for apply and entries;
  a frame is `(D, U, L, R)`. No number it computes has changed.
- **The backend geometries, the least-squares batch's readers and the fitting frontend parse their arguments**
  (`backend/optimization/geometry.py`, `fitting.py`, `uniform_fitting.py`, `regularization.py`; `t3toolbox/fitting.py`).
  Every member of `ManifoldGeometryOps`, `CorewiseGeometryOps` and their uniform twins states its frame, centers,
  coordinates and returns, the uniform frames and points spelled out, and parses its call; the uniform geometries
  state the types of their fields, so a frame or a point of another stack or number of modes than the geometry's is
  refused by name. A frame of another form (a corewise point where a manifold frame is due, the old four-store
  corewise frame) is a `TypeError`, where it was a `ValueError`; the note keeps the way out
  (`pass geom.base_point(x)[0]`). A traced mask is a `TypeError` (it was a `ValueError`). `pack_batch` reads a
  batch's per-mode members by the patterns of its kind in one parse: its refusals are the parser's
  (`y[1] and sample[1] disagree on N[1]`), with a note. The batch reads its sample stack by a parse (`INPUT_JETS`,
  `INDEX`), so a bad sample or index is refused in the parser's words. `local_model` parses the point with a given
  base point, and `check_given_base_point` the frame, the centers and the point before its numerical checks. Newly
  refused, each a mistake: malformed frames, points and directions that a member never read (an identity lift, a corewise `precompute`, `stack_shape`, `point_data`), a
  member of a point given as a list, a draw's indices of more than one axis, a sample whose members disagree on
  `W`, and uniform masks that are jax arrays outside `jit` (`from_point`, `from_frame`). The numbers do not change:
  every recorded call both versions accept gives the same result, bitwise.
- **The optimizers state their types in annotations** (`backend/optimization/optimizers.py`, `optimizer_display.py`;
  `t3toolbox/optimizers.py`). The start and every point they take is written out, `(tucker_cores, tt_cores)` ragged or
  the uniform supercore pair, and each optimizer's result has ranks of its own (`n_opt[i] <= n[i]`), where the
  aliases `Tangent`, `Cores` and `Point` stood and claimed the start's ranks. The backend optimizers parse nothing:
  the geometry they call parses the point. `newton_cg(padded_from=)` is read against `x0` by a parse, so a
  `padded_from` of other mode sizes or another stack is refused in the parser's words
  (`x0.tucker_cores[2] and padded_from.tucker_cores[2] disagree on N[2]`, where it was `padded_from has shape ...
  and stack ...`); one of the other layer still gets the message that says how to convert it. The numbers do not
  change: every recorded call both versions accept gives the same result, bitwise.
- **The sampling engine parses its call** (`backend/sampling/sampling_variables.py`). `sampling_variables` reads the
  frame, the sample, the centers, the directions and the boundary vectors in one parse: the centers, the directions
  and the boundary vectors against the types its signature states, one for both layouts (`ragged or uniform`) and
  for a frame and a corewise point alike (a point `(B, G)` stands for the frame `(B, G, G, G)`), the frame and the
  sample against their rows of the table `_ARGUMENT_TYPES` beside it. A refusal names the argument as
  it was passed (`sampling_variables: sample[2] and sample[0] disagree on W.`, `frame.U[1]`, `coordinates.H`,
  `core_directions.G_dot`), shows both shapes, and ends with the way out the old message gave (`pack_vectors` with the
  frame's padded width, `unpack_vectors`, `pack_index`, `tuple(index)`, the converters of a direction); those
  sentences have one home, `packing._notes`, for the engine and the typed functions on top of it.
  `LeastSquaresOracle.query` reads the sample by the same parse. `y` and the full weight keep their rule
  (`packing._check_against_z`), held variables the shape table. Newly refused, each a mistake that ran or failed
  deep in a contraction: a sample, centers or a direction with fewer or more members than the frame has modes; a
  core, a center or a direction's core given as a nested list where an array is due; on a ragged frame, a
  direction's or the centers' part given as one stacked array (pass `tuple(...)`). Exception types that changed: a
  boundary argument that is another string than `'ones'` is a `TypeError` (as in the typed functions; it was a
  `ValueError`), and so is a 0-d array given as a packed sample or index. At a uniform frame `G_dot` is
  padded as the point's cores are (`ufv_point_cores`), to `max(rL, rR)` on both bond axes, and any other width is refused;
  `Kp` comes back in the same layout. The
  steps of the engine
  (`sampling_steps.py`) and its private helpers state their types in annotations, and a test holds the engine's
  table of shapes to the dense reference's return annotations (`tests/test_engine_table_against_reference.py`); it
  found the reference's `nu_L_dot` stated wrongly at bond `d` in the frame's form, now corrected.
- **`match_types` reads a nested list of integers as numpy reads it**, under the tag `int`, where one array is due
  (an entries index's members): its shape from its lengths, its dtype from its leaves, refused if ragged; a
  traced leaf is read by its shape. And `match_types(..., first=(...))` reads the named arguments before the
  others, so that a conflict in numbers of axes names a later one (`docs/type_patterns.md`).

- **`LiftFactors.bond_pinvs` has `d` factors on the ragged layer too**, where it had `d - 1`: the bond factors
  `T_i^{+eps}` of the interior bonds, then the identity of size `rR[d]` at the last bond, as the uniform layer
  already had. `tv_corewise_lift` and `tv_corewise_lift_transpose` contract every site with its factor, the last
  with the identity, so on finite numbers the lift is unchanged; they refuse lift factors with `d - 1` bond
  factors. Code that builds a `LiftFactors` by hand, or reads `bond_pinvs` beside `bond_svals` (still `d - 1`),
  sees the extra factor.
- **`contract` and `jet_contract` no longer broadcast a size of 1.** On an axis of a group (`W`, `K`, `C`, any
  uppercase letter) or a single letter, a size of 1 on one operand against another size on another used to be
  broadcast by einsum, so a mistake in a stack could give a wrong answer silently; it now raises `ValueError`
  naming the string, the operands and the axis. Where an operand really is the same for every element of a group,
  the string says so by marking that group of its term with `~`: `contract('Cio,~WCo->WCi', ...)`. The jet group
  `P` of `jet_contract` is unchanged: each operand keeps jet sizes of its own. The check reads shapes only and is
  cached on them. Guide: `docs/grouped_contractions.md`, "Sizes are exact".
- **The backend's linear algebra parses its arguments.** `truncated_svd`, `left_svd`, `right_svd`, `up_svd`, the
  four `*_svd_pair`, `pad_safe_svd` (its matrix), `filtered_reciprocal`, `damped_pseudo_inverse`,
  `pinned_completion`, `pinned_leading_columns` and `pad_safe_pinned_completion` (its two matrices), all in
  `backend/base/linalg.py`, now read their arguments with `match_types` (`docs/type_patterns.md`) and refuse a
  wrong shape with a `ValueError` that names the function and the argument, where numpy used to raise. Three
  kinds of input that numpy used to broadcast are now refused: the two arrays of an SVD pair (`left_svd_pair`,
  `right_svd_pair`, `up_svd_pair`, `down_svd_pair`) with stacks that differ, by an axis of size 1 or by their
  numbers of axes, since they are parts of one object with one stack; `pinned` and `seeds` of
  `pad_safe_pinned_completion` with stacks that differ in the same way; and a damping `eps` of
  `damped_pseudo_inverse` or `filtered_reciprocal` with more axes than the matrices' stack. A damping is a number,
  or has the shape of the trailing part of that stack, where an axis of size 1 is the same damping along it.
  `right_svd` and `up_svd` were documented without a stack and always took one; their comments now say so.
- **The chain and T3 functions of the backend parse their arguments.** The functions of
  `backend/algebra/tt_operations.py`, `tt_orthogonalization.py`, `t3_constructors.py`, `t3_conversions.py` and
  `t3_operations.py` (all but `t3_to_vector` and the boundary helpers) now read
  their arguments with `match_types` and refuse a wrong one with an error that names the function and the
  argument. What used to pass and is now refused, each because it is not the object the function is about:
  rank and size sequences of the wrong length (`t3_zeros`, `t3_corewise_randn`, so `TuckerTensorTrain.randn`,
  `t3_core_shapes`, `t3_from_vector`, `tt_change_core_shapes`, `tucker_change_core_shapes`), where a shorter
  sequence silently dropped modes and a longer one was ignored; a T3 whose Tucker and TT cores differ in number,
  in their ranks or in their stack (`t3_to_dense` and `t3_to_tensor_train` silently dropped modes); TT cores whose neighbouring ranks
  differ (`t3_from_tensor_train`, `tt_change_core_shapes`, the zippers, the orthogonalizations);
  canonical factors of different ranks (`t3_from_canonical`); Tucker and TT cores of different forms
  (`t3_absorb_tucker_into_tt`); segments with different stacks (`t3_concatenate`); two weight tuples of different
  lengths (`t3_concatenate_weights`, `t3_kronecker_weights`) or stacks (`t3_concatenate_weights`, and
  `t3_kronecker_weights` for two different stacks; one operand's weights with no stack are taken, as before);
  weights whose stack is neither the T3's nor empty (`t3_absorb_weights`, which used to broadcast them); in the
  zippers, chain `B` with a stack that chain `A` does not end with, and two direction chains with different
  stacks. `TuckerTensorTrain.stack` of T3s with different ranks now names the first rank that differs, where numpy
  raised its own error. A boundary string other than `'ones'` is a `TypeError` in these functions (it was a
  `ValueError`). Newly accepted: a closing vector with the stack `C` in the zippers when chain `A` carries a stack
  `K` in front of it; `t3_weights_consistent` is `True`
  for weights with no stack, as `t3_absorb_weights` takes them. Sizes may be any sequence of integers: a tuple, a
  list, a `range`, a numpy or concrete jax integer array (`match_types`'s `value=` patterns; a traced value is
  refused, saying so). The tangent zippers take their `zippers` as the zipper returns them, a tuple, beside uniform
  chains too.
- **The T3 linear algebra, orthogonalization, SVD, rank and sharing functions of the backend parse their
  arguments.** The public functions of `backend/algebra/t3_linalg.py`, `t3_orthogonalization.py`, `t3_svd.py`,
  `ranks.py` (all but `normalize_max_ranks`) and the T3 functions of `sharing.py` now read their arguments with
  `match_types` and refuse a wrong one with an error that names the function and the argument; `t3_add` and
  `t3_inner_product` of different stacks no longer say `stack_shape mismatch`, and `t3svd(assume_orthogonal=True)`
  on a closed leg wider than 1 says `t3svd: the right boundary leg is closed and has size ...`. What used to pass
  and is now refused: two T3s with different numbers of modes in `t3_add`, `t3_mult`, the `t3m_*` products and
  `t3_inner_product`, which silently dropped the trailing modes of the longer; a T3 whose Tucker and TT cores
  differ in number or rank (the orthogonalizations); a closing vector
  that does not fit the T3's leg in the SVD steps of `t3_orthogonalization`, also where the step does not read it;
  rank sequences of the wrong length (`dense_tucker_svd`, `dense_ttsvd`, where a longer one was ignored, and the
  rank functions); a `stack_shape` of `dense_t3svd` that is not the leading axes of the tensor, which was
  reshaped into another tensor; ranks that are not integers, as everywhere sizes are read; spectra with a stack, or
  as one array, in `edge_condition_numbers` and `compute_continuation_ranks`, where a stacked spectrum's size was
  taken for its rank; rank stores of different lengths in `frame_has_minimal_ranks`, which answered `False`;
  weights of the wrong length or with stacks that differ in `t3_tucker_weights_sharing_residual`. Newly accepted:
  a negative mode `ii` in the orthogonalization steps counts from the end (`t3_left_svd_tt_core` and
  `t3_right_svd_tt_core` used to pair the wrong cores, `t3_orthogonalize_relative_to_*` raised); a list for
  `dense_t3svd`'s `stack_shape`. Stated now, as the functions always did: the per-mode sweeps
  (`t3_up_orthogonalize_tt_cores`, `t3_down_orthogonalize_tucker_cores`) take TT cores that need not form a chain;
  `t3_inner_product_corewise_transpose` takes a `z` with a stack `K` in front of the point's; the sharing residual
  reads only the Tucker factors; `edge_condition_numbers` takes its two lists of any lengths.
- **`TuckerTensorTrain` and `T3Weights` parse their arguments under their own names.** The constructors read
  their arrays with `match_types`, and a misfit says which arrays disagree and on what
  (`TuckerTensorTrain: tt_cores[1] and tt_cores[0] disagree on r[1].`), in place of `Inconsistent
  TuckerTensorTrain.` with the lists of ranks or stacks. The methods that take another object, sizes, sharing
  labels, weights or boundary arguments parse them before they call the backend, so a refusal names the method as
  called and the argument as the user sees it (`TuckerTensorTrain.inner: other.tucker_cores[2] and
  self.tucker_cores[2] disagree on N[2]`), where it used to name the backend function (`t3_corewise_randn`,
  `t3_stack`, ...) or say `inconsistent shapes`, `t3m shape mismatch`, `Wrong number of TT ranks`, `weight widths
  do not match`. What used to pass and is now refused: in `minimal_ranks`, `has_minimal_ranks`,
  `has_numerically_minimal_ranks`, `oversampled_ranks` and `get_minimal_ranks`, which read only whether a boundary
  argument is `None`, a closing vector whose size is not the leg's; in
  `T3Weights.allclose`, weights with no stack against stacked ones, which were compared over the whole stack at
  once.
- **A ragged T3 with a uniform one is refused, and so are a wrong vector length and strings in `xcat`.** Ragged
  works with ragged and uniform with uniform: the binary methods of `TuckerTensorTrain` (`+`, `-`, `*`, `/`,
  `inner`, `t3m`, `allclose`) given a `UniformTuckerTensorTrain`, and those of `UniformTuckerTensorTrain` given a
  `TuckerTensorTrain`, raise `TypeError` naming the method and the two classes and saying how to convert
  (`UniformTuckerTensorTrain.from_t3(x)`, `ux.to_t3()`). `x + ux`, `x - ux` and `x * ux` used to take `ux` for a
  number and build a T3 that failed later; the others raised an `AttributeError`, a `NotImplementedError` or a
  message about something else. `t3_from_vector` and `TuckerTensorTrain.from_vector` refuse a vector whose
  length is not the number of core entries, and give the length they need; a longer vector used to be read only at
  its start. `xcat` (`backend/base/common.py`) joins two arrays, or two tuples or lists: a string is a `TypeError`
  (`xcat('ab', 'cd')` gave the tuple of characters).

- **The frame and coordinates functions of the backend parse their arguments; one term of a stack of tangents is
  a T3 on the tangents' stack.** The public functions of `backend/algebra/fv_operations.py` (all but
  `fv_require_legs_open_or_size_one`, since removed), `fv_conversions.py` and the `fv_*` functions of
  `sharing.py` now read their arguments with `match_types` and refuse a wrong one with an error that names the
  function and the argument; a tangent's coordinates whose stack does not end in the frame's stack `C` are refused
  with both stacks shown (`fv_to_t3: coordinates.V[0] and frame.down[0] disagree on C.`), and a frame and
  coordinates given in the other order say so. `fv_to_t3` returns a T3 with one stack: every frame core is broadcast
  to the coordinates' stack `K + C` (on numpy a read-only view), so a term of a stack of tangents is a stack of T3s.
  `t3_to_dense` now takes a T3 with one stack only, like every other T3 function, and `t3_broadcast_to_common_stack`
  is gone; `tv_to_dense` gives the same numbers as before. `fv_coordinates_from_vector`, and so
  `T3Tangent.from_vector` and `T3CorewiseTangent.from_vector`, refuse a vector whose length is not the number of
  coordinate entries; a longer one used to be read only at its start. Refused before and now with another
  exception: a closing vector in `fv_lift_factors` is a `TypeError` (it was a `ValueError`; the metric's boundary is
  `'ones'` or `None`), and a site beyond the frame in `fv_to_t3` a `ValueError` (it was an `IndexError`); a closed
  leg wider than 1 in `fv_lift_factors` says `fv_lift_factors: the left boundary leg is closed and has size ...`. What used to pass and is now refused: a frame whose stores disagree in number, in
  their ranks or in their stack (every function that takes a frame; most read only the shapes they needed);
  coordinates on a frame stack of size 1 against a larger one (`fv_to_t3`, which broadcast it); two lists of
  coordinate shapes of different lengths (the coordinate constructors); frame weights whose stack is neither a
  trailing part of the coordinates' stack nor empty (`fv_absorb_weights`, `fv_weighted_norm`, `fv_weighted_inner`,
  which broadcast them; `fv_weights_consistent` already said `False`), and two weight tuples of different lengths
  or stacks (`fv_concatenate_weights`, `fv_kronecker_weights`); coordinates whose stack does not end in the stack of
  the sharing companion (`fv_share_tucker_coordinates`, `fv_tied_ambient_directions`,
  `fv_tied_coordinates_residual`, `fv_tied_lift_factors`, which broadcast it); coordinates given as their Tucker
  part alone, `(V, ())`, in `fv_share_tucker_coordinates`, `fv_share_tucker_coordinates_corewise` and
  `fv_tied_ambient_directions`, and a frame without its up store in `fv_centers_consistency_residual` with
  `Vc=None` (half of an object is not the object); in `fv_weighted_inner`, `coordinates_B` with a tangent stack of
  size 1 beside a larger one of `coordinates_A` (an axis of size 1 does not stand for a larger one); in
  `fv_kronecker_weights`, one operand on a trailing part of the other's stack (as `t3_kronecker_weights`). Newly
  accepted: a negative site in `fv_to_t3` counts from the end (from
  `-1` to `-d+1` it built a malformed T3); `fv_to_t3` on supercores with a stack `K` of tangents. Stated now, as the
  function always did: `fv_weighted_inner` pairs each tangent of `coordinates_A` with a `coordinates_B` whose stack
  is a trailing part of A's.
- **The tangent functions of the backend parse their arguments.** The public functions of
  `backend/algebra/tv_operations.py` (all but `tv_stack_tangent_stack` and `tv_stack_frame_stack`, which take trees)
  now read the frame, the coordinates, the centers, the lift factors and the boundary arguments with `match_types`
  and refuse a wrong one with an error that names the function and the argument; coordinates whose stack does not end
  in the frame's are refused with both stacks shown, and a frame and coordinates given in the other order say so.
  `tv_to_dense` adds its `2d` terms as it makes them. Refused before and now with another exception: a closing vector
  in the metric and gauge functions (`tv_orthogonal_gauge_projection`, `tv_oblique_gauge_projection`,
  `tv_project_t3_onto_tangent_space`, `tv_project_dense_onto_tangent_space`, `tv_gauge_residual`, and through them
  `MANIFOLD.inner`, `riesz`, `T3Tangent.gauged` and the rest) is a `TypeError` (it was a `ValueError`); a closed leg
  wider than 1 says `...: the left boundary leg is closed and has size ...`; the refusal names the caller given as
  `who`. What used to pass and is now refused: coordinates, centers, a dense `Z`, a T3 `x` or core directions that do
  not fit the frame, in their sizes, their number or their stack (most functions read only the shapes they used;
  the lift and its transpose read none of the frame's); coordinates on a frame stack of size 1 against a larger one,
  or with no stack at a stacked frame, where the gauge projections broadcast them; in `tv_to_dense`, a closing vector
  on a part of the stack other than none, `C` or `K + C`, or with axes of size 1 standing for the stack's; in
  `tv_corewise_lift` and its transpose, lift factors of another stack, or core directions whose last TT bond is not
  the point's `rR[d]` (it passed through unread); in `tv_concatenate`, a piece whose coordinates do not fit its frame; in
  `tv_project_t3_onto_tangent_space`, an `x` on a trailing part of the frames' stack `C`, or with axes of size 1 for
  `C`'s. Stated now, as the functions always did: `tv_project_t3_onto_tangent_space` projects an `x` with no stack at
  every frame of a stack; `tv_gauge_residual` takes `scale` as before, any shape numpy broadcasts to `K + C` without
  growing it.
- **The padded frames parse their arguments.** `fv_empty_frame`, `fv_padded_frame`, `fv_padded_centers`,
  `tv_align_padded_frame` and `fv_aligned_padded_frame` (`backend/algebra/padded_frames.py`) now read their frames,
  centers, coordinates, ranks and sharing labels with `match_types` and refuse a wrong one with an error that names the
  function and the argument (`fv_padded_frame: old_frame.right[1] and old_frame.right[0] disagree on old_rR[1].`); a
  frame that fits together but is not in the layout of an orthogonal representation still says which core differs.
  The numbers are unchanged, bitwise. `fv_padded_frame`, `tv_align_padded_frame` and `fv_aligned_padded_frame` refuse
  boundary legs and boundary TT ranks other than 1 as before, and the message now says that this is a limitation of
  the implementation. A frame of other than four stores is a `TypeError` (it was a `ValueError`). What used to pass
  and is now refused: in `fv_padded_centers`, old centers wider than the frame on some rank (they were truncated), of
  other mode sizes (they were padded or truncated), with another number of modes than the frame's (`zip` cut them
  silently to the shorter), with a stack other than the frame's (the result took the centers' stack), or with one of
  their two parts empty (the result had one empty part); target ranks given as floats in `fv_aligned_padded_frame` (they were truncated to integers); frame
  cores or coordinates given as nested lists in place of arrays (`fv_padded_frame`, `tv_align_padded_frame`), as in
  the other frame functions.
- **An object of the wrong class is a `TypeError`.** `TuckerTensorTrain.allclose`, `T3Weights.allclose`, `.concatenate`,
  `.kronecker`, `t3_absorb_weights`, `t3_weighted_norm` and `t3_weighted_inner`, given a tuple, an array, `None` or an
  object of another class, raise a `TypeError` that names the argument and the class it must be. They raised an
  `AttributeError`, or a `ValueError` about sizes.
- **`sharing=` and rank caps on a T3.** In the methods of `TuckerTensorTrain` and `T3Weights`, and in the functions of
  `backend/algebra/` (`ranks.py`, `t3_svd.py`, `sharing.py`, `padded_frames.py`), `sharing` given as a set or
  a generator is a `TypeError`: a set has no order, so its labels name no modes. Any ordered collection is taken (a tuple,
  a list, an array, a range, a string). `max_tucker_ranks` and `max_tt_ranks` refuse `True`, which meant a cap of 1; a cap
  of the wrong kind can raise a different one of `TypeError` and `ValueError` than before.
- **The frames and tangents parse their arguments.** `T3Frame`, `T3BasePoint`, `T3Tangent`, `T3Cotangent` and `T3FrameWeights`
  state their types on their fields, and their methods read them with `match_types`: a refusal names the method and the
  array as a user writes it (`other.frame.down_tucker_cores[0] and self.frame.down_tucker_cores[0] disagree on nD[0]`).
  What is accepted is unchanged. Some refusals have another type: a pair of coordinates without its two parts and an
  object of the wrong class are a `TypeError`, as is a closing vector given to a frame's rank methods; a frame without
  sites is a `ValueError`. Adding two tangents outside `jit` takes about 20 microseconds more at three modes; building a
  frame or a tangent takes less than before.
- **The sharing checkers and the tie take the Tucker factors alone** (`backend/algebra/sharing.py`), since factors may be
  shared around a center that is not a TT: `t3_sharing_residual(x, sharing)` is now
  `tucker_sharing_residual(tucker_factors, sharing)`, `t3_tucker_factors_shared(x, sharing, rtol)` is
  `tucker_factors_shared(tucker_factors, sharing, rtol)`, and `t3_tie_tucker_factors(x, sharing)`, which returned a
  T3's two tuples of cores, is `tucker_tie_factors(tucker_factors, sharing)`, which returns the tied factors: a T3 keeps
  its TT cores, `TuckerTensorTrain(tucker_tie_factors(x.tucker_cores, sharing), x.tt_cores)`. There is no alias. The
  numbers are unchanged.
- **The corewise vectors and the geometries parse their arguments.** `T3CorewiseTangent` and `T3CorewiseCotangent` state
  their types on their fields, and their methods, `MANIFOLD`, `shared(MANIFOLD, sharing)`, `COREWISE` and
  `shared(COREWISE, sharing)` read them with `match_types` on the ragged layer (the uniform layer is unchanged): a
  refusal names the method and the array as a user writes it (`ManifoldGeometry.retract: v.frame.down_tucker_cores[0]
  and x.frame.down_tucker_cores[0] disagree on nD[0]`). Newly refused: a closing vector given to
  `MANIFOLD.randn(frame, entrywise=True)` (a `TypeError`, as without `entrywise`), and a `UniformTuckerTensorTrain`
  given to `T3CorewiseTangent.zeros` or `from_vector` (a `TypeError` that names the uniform twin). A tuple where a point
  is due is a `TypeError` (it was an `AttributeError`). `TuckerTensorTrain.pushforward` parses its vector too. Outside
  `jit`, `COREWISE.retract` and the sum of two corewise vectors take about 8 microseconds more at three modes; the
  manifold's metric, retraction and projections up to 25.
- **The uniform T3 functions and classes parse their arguments.** `UniformTuckerTensorTrain` and `UT3Weights` state their
  types on their fields, and their methods, with the public functions of `backend/algebra/ut3_*.py`, read their arguments
  with `match_types` and refuse a wrong one by name. The numbers are unchanged, in the padding too. What used to pass and
  is now refused, in the backend, each because it is not a uniform T3: supercores and masks whose stacks, numbers of modes
  or padded widths differ (numpy broadcast some of them); a `shape` that is not `d` integers within the padded `N`; masks
  that are not boolean numpy arrays, so also `tree_to_jax(data)`, which ran eagerly and failed under jit. In both layers:
  mode sizes or one rank for all given as a float or a boolean. In `minimal_ranks`, `oversampled_ranks` and
  `has_minimal_ranks`, a closing vector longer than the padded leg, which was ignored. `ut3_absorb_weights` takes weights
  with the T3's stack or with none, and no other that numpy would broadcast; `ut3_weights_consistent` is `False` for an
  `x` whose parts do not fit together. A traced shape or mask is a `TypeError` that says to close over it (it was a
  `ValueError` on the masks), and so are a boundary string other than `'ones'` (it was a `ValueError`) and an operand of
  another class (it was an `AttributeError`). The zippers (`tt_zipper_left_to_right`, `_right_to_left`) refuse a tuple
  for one chain beside a supercore for the other, either way round.
- **The uniform frame functions of the backend parse their arguments.** The functions of `backend/algebra/ufv_masking.py`,
  `ufv_conversions.py` and `ufv_operations.py` (all but the stacking functions, `ufv_concatenate`, `ufv_save` and
  `ufv_load`), and the uniform functions of `sharing.py`, read their arguments with `match_types` and refuse a wrong one by
  name. The numbers are unchanged, in the padding too. What used to pass and is now refused, each because it is not the
  object the function is about: a uniform frame, or a pair of coordinates or of centers, whose supercores and masks differ
  in their stacks or numbers of modes (some were broadcast, and `ufv_frame_reverse`, `ufv_segment`, `ufv_point_cores`,
  `ufv_coordinate_shapes` and `ut3_corewise_frame` read only some parts); masks that are not boolean numpy arrays;
  weights whose stack is not the coordinates' frame stack `C` (`ufv_absorb_weights`, where numpy broadcast a size of 1);
  sharing labels that are not one per mode (`ut3_tie_tucker_factors`). `ufv_weights_consistent` is `False` for
  coordinates, masks or weights whose parts do not fit together. A traced shape or mask is a `TypeError` that says to
  close over it (it was a `ValueError` on the masks), and a closing vector given to `ufv_lift_factors` is a `TypeError`
  (it was a `ValueError`).
- **The uniform padded frames parse their arguments.** `ufv_empty_frame`, `ufv_padded_frame`, `ufv_padded_centers`,
  `utv_align_padded_frame`, `ufv_compact_frame` and `ufv_aligned_padded_frame` (`backend/algebra/uniform_padded_frames.py`) read
  their frames, centers, coordinates and ranks with `match_types`. The numbers are unchanged. Newly refused: masks that are not
  boolean numpy arrays; a supercore with another number of modes than the frame's (numpy broadcast it); widths given as floats.
- **The uniform frames and tangents parse their arguments.** `UT3Frame`, `UT3BasePoint`, `UT3Tangent`, `UT3Cotangent` and
  `UT3FrameWeights` (`uniform_tangent_vectors.py`) state their types on their fields, and their methods, with the functions of
  `backend/algebra/utv_operations.py` (all but the stacking functions and `utv_concatenate`), read their arguments with
  `match_types` and refuse a wrong one by name; a method that returns an object with other ranks says them in its signature.
  The numbers are unchanged, in the padding too. A misfit at construction is the parser's message, naming the two parts that
  disagree, where `UT3Frame` printed a table of all its shapes. Newly refused: masks of a frame that are not boolean (integer
  masks made a frame); coordinates given as two lists of slices in place of two supercores; in the backend, a frame or
  coordinates whose supercores and masks differ in their stacks, numbers of modes or padded widths, and a tensor to project
  whose mode sizes are not the frame's. A closing vector given to a function of the metric or the gauge (`gauged`,
  `gauge_residual`, `normalized`, `allclose`, `pair`, the rank functions of a frame, and the geometries on the uniform
  layer) is a `TypeError`, as on the ragged layer (it was a `ValueError`). `fv_require_legs_open_or_size_one`
  (`backend/algebra/fv_operations.py`) is removed: each function checks its legs with `tt_operations.require_open_or_size_one`,
  on the uniform layer with a leg's largest number of real slots over the stack.
- **The uniform corewise vectors and the geometries on the uniform layer parse their arguments.** `UT3CorewiseTangent` and
  `UT3CorewiseCotangent` (`corewise_vectors.py`) state their types on their fields, and `MANIFOLD`, `shared(MANIFOLD, ...)` and
  `COREWISE` (`manifold.py`) read uniform arguments with `match_types` as they read ragged ones; a call that mixes the layers
  is still refused first, with the conversion to use. The numbers are unchanged, in the padding too. Newly refused: a uniform
  corewise vector made of two lists of slices in place of two supercores. An object of another class given to a geometry on
  the uniform layer (a tangent to `riesz`, a base point where a frame is due) is refused by the parse, still a `TypeError`;
  `UT3CorewiseTangent.zeros` of a ragged point is a `TypeError` that says which class to use (it was an `AttributeError`).
- **`+`, `-` and `*` on a `TuckerTensorTrain` state their ranks**, in one `typing.overload` case for each kind of operand (a T3: the ranks
  add, or multiply, at the boundary bonds too; a number: each rank grows by one, or stays; a dense tensor: a dense array). The API pages
  show the cases as written. `t3m`'s docstring said that its result always has boundary ranks 1: that holds when a truncation is asked
  for, and with none the result is the exact product. No behaviour changes.
- **The frontend's signatures say the structure of what they return.** A class's name alone, as a parameter or a return, means
  the ranks, mode sizes and stacks of `self`; a result with other ranks has them written beside the class (`squash_tails`,
  `reverse`, `segment`, the SVDs and orthogonalizations, `t3m`, `pushforward`, the weights' `concatenate` and `kronecker`, the
  geometries' `retract`), with sums and products where ranks add or multiply. The test suite checks these on every push. No
  behaviour changes.
- **`match_types` reads a size worked out from others**, `(n[i]+ny[i], N[i])` or `(2*a+1,)`, and checks it against them: for
  what a function returns, where ranks add or multiply. `class_pattern(cls)` gives the pattern that a class states on its
  fields (`backend/base/type_patterns.py`).
- **The type variable `RaggedOrPacked` is now `RaggedOrUniform`** (`backend/base/common.py`): one word, uniform, for the
  form with one array. What it allows is unchanged. There is no alias.
- **Plumbing leaves the public interface.** `xcat`, `xappend`, `xprepend`, `ragged_scan`, `numpy_scan`, `ragged_map`,
  `numpy_map`, `readonly_mask_copies`, `require_pads_cover` (`backend/base/common.py`),
  `tt_boundary_is_open`, `tt_boundary_vector`, `require_open_or_size_one`, `tt_require_open_or_size_one`,
  `ut3_boundary_vector`, `require_unstacked_for_regularizer`, `normalize_max_ranks`, `tree_depth`, `get_first_leaf`
  and `trees_have_same_structure` are no longer in their modules' `__all__` (so not in a star import, nor in the API
  reference); they are still importable by name.
- **The default trust radius of `newton_cg` is 1.1 times the Gauss-Newton Cauchy length** (`tr_radius0=None`); it was that length itself, which is also
  the length of the first Gauss-Newton CG step, so rounding decided whether that step reached the boundary. The steps of a trust-region fit
  (`hessian='exact'` or `'switch'`, or `step_control='trust_region'`) can differ a little; a `tr_radius0` you give is used as before.

### Changed
- **On jax a call of the sampling engine is one compiled program**, where each of its operations was compiled by itself: `sampling_variables`, and the sampling functions,
  their transposes and Hessians, which call it. For one rank level of a fit, on one kind of GPU (NVIDIA A100), the engine calls outside CG compiled 5 programs in 2.9 s where
  they compiled 16 in 4.7 s (ragged), and 7 in 2.8 s where they compiled 31 in 5.0 s (uniform). A call at new shapes compiles again, and on the uniform layout also one
  with new masks. `compiled=False`, of `sampling_variables`, of the sampling functions and methods (`x.probe(ww, compiled=False)`) and of a `Plan`, runs the call
  operation by operation as before: for a ragged tensor with many modes whose calls are few or keep changing shape (one CPU, probes with first-order jets: 22.7 s to
  compile at 64 modes, against about 5 s), or when a ragged Gauss-Newton product on the whole sample stack must fit in memory (one kind of GPU: 1.7 to 2.5 times the peak as one program at 8 modes, other ragged calls 0.62 to 1.06 times, uniform 0.48 to 0.68). See
  `docs/sampling_variables.md`, "On jax a call is one compiled program".
- **`newton_cg(use_jit=True)` compiles each part of a step as one program**, where only CG was one: the frame at the new point, the gradient with its Riesz image, the inner
  products and quadratic forms, the curvature data, the retraction, the objective at a trial point and the frame of the zero reference. For one rank level of a Gauss-Newton fit (six modes of size 40, TT
  ranks 3 to 4, 20,000 applies; one CPU) jax compiled 14 programs where it compiled 138 (ragged; the level took 8.0 s instead of 13.6 s), and 14 where it compiled 280
  (uniform; 15.4 s instead of 27.9 s). A second fit at the same ranks compiles nothing, as before. `Plan(compiled=False)` leaves only CG as one program. A regularizer of
  your own is traced by jax in its `value` and `gradient` too, as it was in its `hessian`.
- **Docstrings say two things they did not**: a file holds one object, so a second one saved into the same open file hides the first from `load` (`save`); and `orthonormalized` does not take
  a covector along, so orthonormalize the frame first and make the vectors and covectors at the new one.

### Added

- **`ambient_to_cotangent(frame, z)`**, in `tangent_vectors` and in `t3toolbox.uniform`: the covector `v -> <v, z>` of a tensor on the tangent vectors at a frame, orthonormal or not.
  `MANIFOLD.project_ambient(frame, z)` is its Riesz image. In the backend: `tv_t3_to_cotangent`, `tv_dense_to_cotangent`, `utv_ut3_to_cotangent`.
- **`v * s`, `s * v` and `v / s` take one number for each vector of a stack**, for tangent vectors, cotangents, and the vectors and covectors of the core space, ragged and in
  `t3toolbox.uniform`: `s` has shape `()` or that of the whole stack, `K + C`, and vector `c` is scaled by `s[c]`. They took one number only. In the backend, `utv_scale` takes a number for a whole
  stack too, and `corewise_stack_scale` keeps the precision of its arrays when it is given a Python number.
- **`orthonormalized`: an orthonormal frame of the same space.** The space of tangents of the result contains that of the frame given, and equals it where the cores have full rank within
  their ranks. A method of `T3Frame`, and of `T3BasePoint` and `T3Tangent`, which keep their tensors; in `t3toolbox.uniform`, `frame_orthonormalized`, `base_point_orthonormalized` and
  `tangent_orthonormalized`; in the backend, `fv_orthonormalized` and `ufv_orthonormalized`. Both also return the messages that connect
  the new frame to the old one's environment.
- **The alignment functions take an old frame that is not orthonormal**: `fv_aligned_augmented_frame` and `T3Tangent.align_augmented`, and `aligned_augmented_frame` and
  `tangent_align_augmented` of `t3toolbox.uniform`. From such a frame they returned one that was not orthonormal either. The frame returned is now orthonormal, and its space contains that of
  the old one; an orthonormal old frame stands in it up to rounding, where it stood bit for bit. With `sharing=`, a frame whose down cores are not equal within each group is refused in
  safe mode; the core of one mode silently replaced the others'.
- **Fits of a uniform T3 whose masks stand apart: `(x, masks), stats = newton_cg(ut3.MANIFOLD, batch, (x, masks))`.** `newton_cg`, `gradient_descent`, `mc_sgd`, `adam`, `local_model`,
  `plan_within`, `measured_plan` and `augmented_start` take the geometries of `t3toolbox.uniform` and the pair of the arrays and the masks, and return pairs. With `use_jit=True` the masks are data of the
  compiled programs: a fit at other ranks in arrays of the same widths compiles nothing. In the backend, `UT3ManifoldGeometryOps(shape)` and `UT3CorewiseGeometryOps(shape)`, whose
  points are `(cores, masks)`.
- **What the ranks of a frame allow**: `T3Frame.orthonormal_ranks`, the largest within the frame's that an orthonormal frame can have, with `has_orthonormal_ranks`; and
  `T3Frame.has_tangent_space_ranks`, whether the space of tangents is no larger than the tangent space at a T3 of the frame's minimal ranks. In `t3toolbox.uniform`, `frame_orthonormal_ranks`,
  `frame_has_orthonormal_ranks`, `frame_has_tangent_space_ranks`. In the backend, `ranks.compute_orthonormal_frame_ranks`, `frame_has_orthonormal_ranks`, `compute_frame_minimal_ranks`,
  `compute_tangent_space_dim`, `frame_has_tangent_space_ranks`.
- **`map_over_stack(func, x, masks, ...)`**, in `t3toolbox` and in `t3toolbox.uniform`: `func` of each element of a stack, in nested tuples shaped like the stack. It takes the objects of
  either layer that have `unstack()`, and is for what has no result for the stack as a whole: an operation that takes no stack, such as a dense tensor with an open leg on the uniform layer, or
  values whose shapes differ from one element to the next.
- **`ut3.compact(x, masks)`**: the same T3 with the real slots first on every edge but the boundary legs, where a sum or a product left gaps. In the backend `ut3_compact`.
- **The elementwise product of two uniform T3s**: `x.elementwise_product(y)`, with `x_masks.kronecker(y_masks)` for its masks. In the backend `ut3_mult` and
  `ut3_kronecker_masks`. All ranks and widths multiply, those of the boundary legs too; nothing is rounded, compacted or closed.
- **`t3toolbox.uniform`: `continuation_ranks` and `UT3Masks.augmented`**, for growing ranks inside fixed widths: the masks with more real slots, through which
  `ut3.apply_masks(x, masks)` is the same tensor; and the augmented frames `augmented_base_point`, `base_point_at_augmented_frame`,
  `tangent_align_augmented`, `aligned_augmented_frame`. In the backend `ut3_augment_masks` and `ut3_continuation_ranks`; `ufv_aligned_augmented_frame` with masks on jax compiles one loop for every
  set of ranks.
- **`t3toolbox.experimental.rank_continuation.fit_with_rank_continuation`**: rank continuation on the uniform layer, from the proposal of ranks to the choice of the level.
- **`t3toolbox.save(file, x)` and `t3toolbox.load(file)`** for every object of the library: a T3, a frame, a base point, a tangent or cotangent vector, a vector or covector of the core space. The file says
  which it is. A uniform object of `t3toolbox.uniform` goes with its masks, `save(file, x, masks)`, and comes back as the pair. `ut3.save` and `ut3.load` do the same for uniform objects, where
  they knew a T3 only. The methods `save` and `load` of the classes write and read the same files. In the backend `ufv_frame_save`, `ufv_base_point_save`, `ufv_coordinates_save` and
  `ut3_corewise_save`, each with its `_load`.
- **`t3toolbox.uniform`, from the classes that hold their masks:** `corewise_allclose`, `to_t3corewisetangent`, `to_t3corewisecotangent`, `from_t3corewisecotangent`, `stack` and `unstack` of core-space vectors,
  `random_orthogonal_frame_like`, `zeros_like`, `coordinate_shapes`, `groups` of a shared geometry, and the parts by name: `tucker_coordinates`, `tt_coordinates`, `tucker_centers`, `tt_centers`. `randn` of the geometries
  has `zero_padding=` again, `True` by default: its padding is zero, where it held the raw draw.
- **`UniformTuckerTensorTrain.widened(n=, r=)` and `narrowed(n=, r=)`**, and `ut3_narrowed` beside `ut3_widened` in the backend: the same uniform T3 at larger or
  smaller padded widths. `narrowed` drops trailing padding, and raises if a real slot would be lost.
- **`sampling_variables` can split its samples over several devices**: with `mesh=mesh`, a `jax.sharding.Mesh`, the first axis of the
  sample stack `W` is split over the devices. Each works on its own samples, the sums are added up, and what keeps `W` stays where
  its samples are. No sample is moved: an array laid out otherwise raises (inside `jax.jit` this cannot be checked).
  `Plan(mesh=mesh)` does the same for a fit. Minibatch draws from a split batch are not supported. It needs a jax with
  `jax.lax.pcast`; 0.4.30 does not have it, and `mesh` raises there (a limitation).
- **Which two operands are contracted first can be chosen, and the default is a rule of the library.** `contract(..., first=(i, j))`
  names the first pair of a contraction of three operands; `sampling_variables(..., first_pairs={'PWCa,Caib,P~WCi->PWCb': (1, 2)})`
  does so for the steps of the sampling engine, whose strings are listed in `sampling_steps.THREE_OPERAND_STEPS`. A contraction of
  three operands always runs as two contractions of two, and the default, on numpy and jax alike, is the pair with the smallest
  intermediate result (`docs/grouped_contractions.md`); before, numpy took a pair by the letters of the string and jax the fewest
  multiplications. A product of jets now carries, among jets with equally many slots, the one with the stack of directions.
  Results change only by rounding.
- **`sampling_variables` can run its samples in sequence, to save memory**: with `chunk_ndim=k` a chunk is the last `k` axes of the sample stack `W`, contracted at
  once, and the axes before them are run in sequence, one chunk after another. The result is the plain call's, to rounding. `None`, the default, contracts all
  at once, as before (`docs/sampling_variables.md`, "Many samples").
- **A fit of many samples in little memory**: `newton_cg(geometry, batch.chunked(1000), x0, plan=fitting.Plan(chunk_ndim=1))` contracts 1000 samples at a time.
  `Plan` is a record of how the engine runs a fit; `newton_cg`, `mc_sgd`, `adam`, `gradient_descent`, `local_model` and `augmented_start` take it, and it reaches
  every query, the display's included. `chunked` folds a batch's samples into `W = (A, B)` and fills the last chunk with zero samples. In the backend
  `fit_variables` requires a `plan`: `Plan()` for the defaults (`docs/fitting_and_optimization.md` §2.5).
- **Two more settings of `sampling_variables`**, which change its time and memory and not its result: `over_orders='loop'` or `'scan'`, how jets are
  multiplied (the default is by layout, as before), and `sites_at_once=True`, the per-site maps of the uniform layout on jax all at once
  (`docs/sampling_variables.md`, "Loops over the jet orders, and over the sites").
- **A `Plan` carries every setting of the engine, and what a model holds**: `first_pairs`, `over_orders`, `sites_at_once`, and `hold`, the variables a
  model computes when it is built and gives back to every later query. `recomputed_names(model)` lists the variables that each exact Hessian product
  computes again although they do not depend on the direction, with their memory; on `hold` they are computed once (`docs/fitting_and_optimization.md` §2.6).
  Only a model's build asks the engine for them: a trial point's objective, for one, no longer makes arrays that nobody keeps.
- **`plan_within` chooses the chunk size and the hold list for the memory you have**: `plan, B, account = fitting.plan_within(geometry, batch, x0, memory=60e9)`,
  then `newton_cg(geometry, batch.chunked(B), x0, plan=plan)`. It reads the working memory of the fit's queries from XLA on jax, without running
  them, and from small runs on numpy, and returns the memory it predicts (`docs/fitting_and_optimization.md` §2.7).
- **`measured_plan` chooses a plan by timing it**: `plan, B, table = fitting.measured_plan(geometry, batch, x0, memory=60e9)` starts from `plan_within`'s answer
  and times the fit's own Hessian product with other chunk sizes, jets by loop or scan, the sites at once, a longer hold list, and which two operands each
  step contracts first, one setting at a time, each only where it fits the memory. Most fits do not need it. The search over pairs is the slow part, and `pairs=False` skips
  it. On an NVIDIA A100, eight large problems with `pairs=False` took 23 to 197 s a call and the product became 1.06 to 1.68 times faster; with the pairs, a medium
  apply fit took 190 s and the pairs alone gained 1.47 times, and a medium exact fit with jets was stopped at 20 minutes with no gain from the pairs. The table has the time and the memory of every candidate (`docs/fitting_and_optimization.md` §2.7).
- **`plan_within` raises where it returned a tiny chunk**: it returns none below the smallest it measures, 256 samples on jax and 16 on numpy. With an odd
  number of samples and a budget that held the batch and not its padding, it returned `B = 1`, and a Gauss-Newton product then took 340 times as long as at 4,096
  (NVIDIA A100, with jets). The `ValueError` gives the numbers, the padding's among them, and the ways out.
- **`plan_within` refuses a `plan` with a `mesh`**, a limitation, and says how to plan for several devices; it failed with a message about its own trial batch.
- **A fit keeps one model in memory, not two**: `newton_cg` and `gradient_descent` free a model before they build the next. A `callback` that keeps the `info` it
  is given keeps that model in memory. With `use_jit=True` a numpy batch is moved to the device in once its memory at the peak, where it took twice (measured on
  an NVIDIA A100). And on jax a call in sequence (`chunk_ndim=`) is one compiled program that makes its results in place, where it held them twice.
- **A warning when a fit runs in reduced-precision float32 on a GPU.** On some GPUs (measured on an NVIDIA A100) jax's
  default computes float32 matrix products to about three digits. `newton_cg`, `mc_sgd`, `adam` and `gradient_descent`
  now warn when a fit is about to run in float32 on a GPU with `jax_default_matmul_precision` unset, and name the two
  remedies. The library does not change the setting, which applies to the whole process.
- **Docs:** a new how-do-I page, "How do I run on a GPU?" (`docs/howdoi/gpu.md`), and a section "Which is faster" on the
  ragged and uniform page (`docs/howdoi/ragged_uniform.md`).
- **`sharing=`** on `minimal_ranks`, `has_minimal_ranks` and a frame's `tangent_space_dimension`, on both layers: the ranks and the dimension for Tucker factors tied
  within each group. In the backend, `ranks.has_minimal_ranks`. `frame_has_minimal_ranks` called the frame of a minimal shared T3 non-minimal where one mode alone cannot fill the
  shared rank.
- **`allclose` of T3s takes `left_boundary` and `right_boundary`**, for both operands, as `to_dense` does.
- **A dense tensor or a number on the left of a T3**: `X + x`, `X - x`, `1.5 + x`, `1.5 - x`. Python's `sum(xx)` now runs and starts from
  the number 0, which adds 1 to every rank; `sum(xx[1:], xx[0])` does not.
- **Uniform T3s padded to different mode widths `N`** have a `direct_sum`, an `inner`, an `allclose` and a `ut3_weighted_inner`.
- **On the uniform layer**: `direct_sum_stack(axis=)`; `size` and `data_size` of a T3, the real entries counted; `reverse`, `stack` and `unstack` of `UT3Weights`; `UT3Masks`
  at the top level.
- **`safety.frames_equal` takes frames**, not only their raw arrays.
- **`safety.cores_equal(cores1, cores2, core_ndim)`**: whether two sequences of cores are equal up to rounding, each core of each stack element by itself.
- **In the backend**: `ranks.t3_ranks`, the ranks of raw cores; `ufv_conversions.t3tangent_to_ut3tangent` and `ut3tangent_to_t3tangent`; `common.tree_to_numpy`.
- **Uniform signatures state the array's own shape and which slots are real**: `Spec(shape='(d,)+C+(n, N)', real='(mn[i], N[i])')`,
  and `value='mn'` for a mask (`docs/type_patterns.md`, section 5). `match_types` compares the masks and the padded widths of
  arguments that share a letter, so two parts of one uniform object that are padded differently, or masked differently, are
  refused in the backend too; some refusals are worded differently.
  The form `Annotated[NDArray, Spec(len='d', elm_shape=...)]`, and the tag `uniform`, are gone: they raise a `SyntaxError` that shows
  what to write.
- **Signatures can state what holds of an object as a whole**: `Spec(frame='F', point='X', properties='orthonormal frame, tied')`,
  and `safety.check_numerical_properties(f, locals())` checks, in safe mode, those that need the numbers; `match_types` checks
  `minimal ranks`, `prefix masks`, `squashed` (boundary legs of size 1) and the structure of a frame, in every mode.
  `Spec(limitations=)` takes the same words, for what the implementation asks and the mathematics does not. A stacked start of an
  optimizer is now a `ValueError`, where it was a `NotImplementedError`. The geometries of
  `t3toolbox.manifold` do so; what they refuse is unchanged, and some refusals are worded differently.
- **A signature says which stack must be empty with an equation**, `Spec(limitations='C=()')` or, with a condition, `Spec(limitations='C=() if rtol')`,
  and `match_types` checks it (`docs/type_patterns.md`, section 7). The optimizers, `augmented_start`, `continuation_ranks`, `align_augmented` (no stack `K` of vectors)
  and the truncations by `rtol` or `atol` state it. They refuse what they refused, with a `ValueError` as before, worded differently: the message shows the array and its axes.
  `down_svd_tucker_core`, `left_svd_tt_core`, `right_svd_tt_core`, `up_svd_tt_core` and the two `align_augmented` refuse a stack under their own names, where the message
  named a function of the backend.
- **A signature can say that one size is at least another**: `Spec(value='(nD[0],...,nD[d-1])', bounds='nD >= old_nD')`, on an argument; `match_types` checks it,
  families entry by entry. The language: `docs/type_patterns.md`, section 7.
- **A signature can say which members of a sequence are tied**: `Spec(..., tied_by='g')`, where `g` is the `name=` of the argument with a label for each member. `match_types` checks
  that tied ranks and masks are equal and that tied arrays have equal shapes.
- **A signature can say that a return has one property if an argument has another**: `Spec(properties='orthogonal(tt[0]) if x is orthogonal(tt[d-1])')`
  (`docs/type_patterns.md`, section 7). `reverse` and `segment` of a T3 state so what they do to left- and right-orthogonal form.

### Fixed

- **An alignment step returns an orthonormal frame also where the end cores of the augmented frame given have numbers in their new slots** (`T3Tangent.align_augmented`,
  `tangent_align_augmented` of `t3toolbox.uniform`); the end cores came back shorter than unit vectors. Under the limitation that the boundary legs have size 1, they are the old
  frame's, as unit vectors, and what stood in the new slots is not kept. In the backend, `ufv_orthonormalized(split=)` drops it.
- **A local model of `t3toolbox.uniform` with a regularizer**: `objective_value`, `evaluate`, and the backend's `objective` and `regularization` raised `TypeError`.
- **A sharing in which every label is different** (`shared(MANIFOLD, 'abc')`) is the unshared case in a local model too. `gn_hessian`, `hessian`, `quadratic`, `gn_quadratic` and `evaluate` raised `TypeError`.
- **`t3_entries_ambient_transpose` of one sample on jax is in double precision** where its `c` was made from a Python number; it came out in single precision.
- **`stacking.stack` over no axes keeps the shape `()`** of a number; on numpy it became `(1,)`.
- **An integer array of shape `()` is taken as a rank cap, and wherever else an integer is asked for**: `t3svd` and its relatives, `oversampled_ranks`, the passes and the oversampling of the alignment,
  `switch_k`, `pack_vectors`, `pinned_completion`.
- **`IdentityRegularizer` keeps its strength as a Python float**, so that an array of shape `()` works with `use_jit=True`; a list, or an array with axes, raises `TypeError`.
- `x - [2.0]` is refused as `x + [2.0]` is, and the `stack` methods of the ragged classes refuse an empty tree by name.
- **`adam` on a manifold geometry raises a `ValueError` that says why, where it cannot run**: where the gradient's arrays do not have the shapes of the cores, as with shared factors whose
  up rank is below the Tucker rank. It failed with numpy's `operands could not be broadcast together`. Use `COREWISE` for `adam`, and `mc_sgd` or `newton_cg` on
  a manifold geometry.
- **`probe_rescale_direction` and `apply_rescale_direction` take a sample with no jets**, `order = ()`: the factor is an empty product, and the sample and the data keep their values. They
  raised `ValueError`.
- **`fit_with_rank_continuation` refuses a start with a stack by name** (`ValueError`), and says what to do instead. It failed with `only 0-dimensional arrays can be converted to Python scalars`.
- **Weights with a `nan` do not count as shared** (`has_shared_tucker_weights` of the experimental weights, on both layers; backend `t3_tucker_weights_sharing_residual`,
  `ut3_tucker_weights_sharing_residual`). A `nan` in the first weight vector of a group gave the residual 0. The residual is `nan` now.
- **Factors or vectors with a `nan` do not count as shared or tied**, on both layers (`has_shared_tucker_factors`, the tied-vector check of a shared geometry; backend `tucker_sharing_residual`,
  `ut3_sharing_residual`, `fv_tied_coordinates_residual`, `ufv_tied_coordinates_residual`). A `nan` in the first factor of a group, or in the coordinates, gave the residual 0. The residual is `nan` now.
- **`UT3Masks` and `UT3FrameMasks` can be printed inside a compiled function that takes them.** The ranks have no values there and the `repr` raised; they are printed as `[3 traced]`, for 3 edges.
- **A unit vector's index is counted from 0, and one that is out of range raises `ValueError`**, a negative one too, on both layers: `tangent_unit` of `t3toolbox.uniform`, `T3Tangent.unit` and its uniform twin
  (backend `ufv_coordinates_unit`, `fv_coordinates_unit`). One past the end raised a bare `IndexError`, and a negative one counted from the end, of the padding on the uniform layer.
- **Stacking tangents, cotangents or base points that already have a stack `C` of frames**, on both layers (`stack_frame` and a point's `stack`; backend `tv_stack_frame_stack`,
  `utv_stack_frame_stack`). The coordinates and centers got the new axes after `C`, and the frames before it. With as many pieces as `C` is long the result was wrong and nothing was
  said. They follow the frames now: `K + C_new + C`.
- **`transport` of `t3toolbox.uniform` says which stacks it takes** (`ut3.MANIFOLD`, a shared geometry, backend `utv_transport`): the stack of the old frame ends with that of the new
  frame, a limitation. Vectors at one frame, each sent to a frame of its own, were allowed by the signature and refused by an error about the shape of a mask; the refusal now says
  which stacks fit.
- **`down_orthogonalize_tucker_supercores` and `up_orthogonalize_tt_supercores` read each mask that is left out as "every slot is real"**, whichever others are given. A `row_mask` without a
  `col_mask` gave another tensor, and a `col_mask` or an `out_mask` without a `row_mask` was ignored. They read the cores through the masks, where junk in padded slots
  reached the result unless the caller had zeroed it, and refuse a mask of another dtype or shape.
- **`utv_corewise_inner` refuses an `n_stack` above the number of stack axes**, with a `ValueError`. It summed one axis too few and could return an array with a core axis in it.
- **The gauge and orthogonality residuals take an edge of rank 0, or stored at width 0**, on both layers: `gauge_residual`, `is_gauged`, `t3_orthogonality_residual`,
  `ut3_orthogonality_residual`. A maximum over no entries raised.
- **Two legs stored at width 0 fit each other** (`ut3_require_same_slots`, and with it the joining of two such pieces). A numpy error about a reshape was raised.
- **Frames that differ by rounding are one frame**, on both layers. The check that two vectors are at one frame (`safety.frames_equal`) compared each entry relative to
  itself, so an entry that is 0 in one frame and 1e-16 in the other made them two: adding tangents at the frames of `x` and of `(x * 3.0) / 3.0` was refused at 20 of 50
  seeds. It now compares each core of each stack element in norm, `‖A − B‖ ≤ rtol · max(‖A‖, ‖B‖)`, with the same `rtol`. So does the check that a companion of shared
  factors (`shared_data=`) was made at this base point.
- **On the uniform layer, a transpose of `probe`, `apply` or `entries` with an open leg and a stack of directions** raised a broadcasting error, or, where the stack was
  one axis as long as the leg, silently dropped elements of it: the leg's mask was laid along the stack.
- **A uniform manifold fit runs from a start padded wider than its modes**, `n > N`, where the second step raised.
- **A ragged T3 with exactly six modes is no longer taken for a uniform frame** by the check that an argument is squashed (boundary legs of size 1).
  The six Tucker cores were read as a uniform frame's six fields, so `local_model`, `plan_within` and the optimizers refused a ragged point with `d = 6` when its
  entries were large ("its boundary legs have sizes 70 and 40"), and raised `TracerArrayConversionError` under `jit`. Other `d` were not affected.
- **The manifold retraction is accurate at any norm.** Its relative error grew like `eps * |x|` (and like `eps / |x|` for a small tensor), on both layers, shared or not:
  2e-8 at a norm of 1e8, and at 1e17 no digit was right, so a fit of a tensor of norm 3e17 took rounding noise for its trial points. The T3 of doubled ranks that represents
  a tangent (`T3Tangent.to_t3`, `UT3Tangent.to_ut3`, backend `tv_to_t3`, `utv_to_ut3`) put blocks of size 1 beside blocks of the size of the tensor in one core. The T3-SVD that
  truncates it is now accurate for such cores: the next entry.
- **`norm`, `inner` and `t3svd` keep their digits where the blocks of a core differ much in size**, on both layers, as in the T3 of a pushforward along a very small or very large vector, or of such a
  tangent: for a vector of size `c` the relative error was about `eps c` or `eps / c`, and no digit was right at `1e17` and `1e-17`. It is at rounding now. The orthogonalizing sweeps they stand on
  (`tt_left_orthogonalize`, `tt_right_orthogonalize`, the down-orthogonalizations of the Tucker cores) now factor each core with an error that is relative to each of its columns, and not to the largest.
  The cores they return are what they were, up to rounding and the signs of the basis vectors.
- **The T3-SVD works at norms whose square is not representable**, above about `1e19` in float32 and `1e154` in float64. The uniform `t3svd` and `retract` returned nan
  there under jax, and raised `LinAlgError` in numpy; the ragged `t3svd` with `rtol` or `atol` kept the wrong ranks, also for small tensors, of norm
  below about `1e-20` in float32 and `1e-155` in float64. The norms inside `truncated_svd` and `pad_safe_svd` are now taken of the matrix divided by its largest entry.
- **`allclose` and `norm`, on both layers, and the ragged `x - y` are right at norms whose square is not representable.** In numpy, `x - y` could come out as the zero tensor and
  `x.allclose(2 * x)` was `True` for a norm above about `1e19` in float32 and `1e154` in float64 (under jax also nan); `allclose` was also `True` for any two tensors of norm
  below about `1e-23` in float32 (`1e-19` under jax) and `1e-162` in float64, and `norm` returned inf or 0 there. The norms inside `t3_even_out`, `t3_norm` and their uniform twins are now taken
  of a core divided by its largest entry. `inner` and `norm` with `use_orthogonalization=False` returned nan or 0 for a tensor of ordinary norm with a very large and a very small core;
  they now even the cores out first. With that option `norm` still squares the norm, so it is limited to norms whose square is representable.
- **The frame of a base point is right at norms whose square is not representable**, on both layers (`t3_orthogonal_representations`, `MANIFOLD.base_point`). Its two end cores,
  `L[d-1]` and `R[0]`, were 0 for a norm above about `1e19` in float32 and `1e154` in float64, so the frame was not orthonormal. For a norm below about `1e-23` in float32
  (`1e-19` under jax) and `1e-162` in float64 they were a unit core that had nothing to do with the tensor, and `is_orthogonal` was `True`. The centers were right. The core is now
  divided by its largest entry before it is normalized.
- **A finished model's arrays are freed when the model is.** Under `use_jit=True` what each earlier model of a fit held stayed in memory until Python's garbage collector ran:
  the two helpers that split raw data into traced arrays and static structure (`partition_static`, `rebuild_static`) were closures that call themselves, and such a function
  holds its arrays in a reference cycle. On a GPU three fits went over a 16 GB budget (17.3, 19.0 and 19.5 GB); with the fix their peaks are 1.01 to 1.02 times `plan_within`'s
  prediction. The two walks are now plain functions.
- **`MANIFOLD.norm` and `is_gauged` of a tangent are right at norms whose square is not representable**, on both layers, and with them `coordinate_norm`, `normalized`, `allclose` and
  `gauge_residual` of a tangent. Above about `1e19` in float32 and `1e154` in float64 the norm was inf, and `is_gauged` was `True` for every tangent; below about `1e-23` and
  `1e-162` the norm was 0, and `is_gauged` was `False` for a gauged one. The backend's `corewise_stack_norm`, `tv_gauge_residual` and `utv_gauge_residual` had the fault. The norm is now
  taken of the coordinates divided by their largest entry.
- **A quotient by a tiny number is right.** `x / s` of a T3, `v / s` of a vector or covector, and `normalized` multiplied by `1 / s`, which overflows for `s` below about 6e-309 (3e-39
  in single precision): `(x * 1e-305) / 1e-310` was not finite. They divide now, on the ragged layer and in `t3toolbox.uniform`.
- **Sizes are right at entries whose square is not representable**, in more places: `coordinate_norm` and `allclose` of the vectors of the core space (`corewise_allclose`), `allclose` of ragged
  frames and base points, `PackedVectors.allclose`, the backend's `corewise_norm`, and the four residuals behind `has_shared_tucker_factors` and the tied check of a shared geometry. At entries
  of 1e200 or 1e-200 a vector was close to its double, and unrelated Tucker factors of size 1e-200 counted as shared. All use `corewise_stack_norm`.
- **The consistency residual of a base point returns where the products of the cores overflow**, with `nan` for those stack elements (`consistency_residual`, `is_consistent` and their
  twins, on both layers). At cores of size 1e200 the call could run forever, inside numpy's SVD of a matrix with an `inf`.
- **Arithmetic keeps shared Tucker factors tied.** `s * x`, `-x`, `x / s` and `x - y` multiplied one Tucker factor of the group, and `shared(...).base_point`, which averages untied
  factors, then gave another tensor (off by a fifth for `2 * x`). The number goes into the last TT core, on both layers.
- **Degenerate points on the uniform layer.** A tensor whose every Tucker rank, or every TT rank, is 0 is padded to width 1 by default; a width of 0
  made `t3svd`, `base_point` and `retract` fail inside numpy. A tangent of one mode (`d = 1`) has its `to_ut3`, `to_dense`, `retract` and `transport`,
  which raised a `NotImplementedError`.
- **A rank cap of 0 gives rank 0**, the zero tensor, on both layers and in the dense decompositions; it kept rank 1. A tolerance alone still keeps
  at least rank 1.
- **The relative step `‖Δx‖/‖x‖` in Newton's display and history** (`step_rel`) measured the point by its stored cores, padding included: too small on the manifold for a
  tensor of small norm, by a factor of 20 at norm 0.17. Both lengths are now in the geometry's metric. The fits are unchanged.
- **`allclose` of two forms of one large tensor** was `False` when they hold their scale in different cores (a left- and a right-orthogonal T3 of norm `1e8`).
  It now spreads the scale evenly first (`t3_linalg.t3_even_out`, `ut3_linalg.ut3_even_out`).
- **The T3-SVD with shared factors gave another tensor when the factors were tied only up to rounding** and had orthonormal rows, with errors as
  large as the tensor: the factors were orthogonalized one by one before the tie was made exact. It is made exact first.
- **Uniform T3s with gaps between their real slots, as after `x + y`, were read wrongly** by `rank_adjustment_sweep`, by
  `t3svd(assume_orthogonal=True)` and by the orthogonal representation of a left-orthogonal T3: another tensor came back.
- **A uniform manifold fit started from a T3 with gaps between its real slots, as after `x + y`, went wrong**: a worse fit, at times the zero tensor. The
  start's slots are put in order first.
- **The uniform `augmented_start` on a shared geometry took a point whose factors were not tied**, and started from another tensor. Refused, as on the
  ragged layer.
- **The uniform `project_ambient` works with a single mode.**
- **`LocalModel.evaluate` takes a stack of trial vectors**, as the model's other members do.
- **The backend geometries have `pair(frame, covector, vector)`** beside `inner`, which is the metric.
- **A regularized local model takes a stack of points.** It was refused for a reason that no longer holds. `curvature_damping` in the backend
  takes one number for each of them.
- **Single precision is kept.** Sums of T3s, `sum_stack`, the retraction and the T3 of a tangent, the uniform T3-SVD and others returned some cores in
  float64 from numpy cores in float32.
- **`UT3Tangent.sum_tangents` takes several axes**, as the ragged one does.
- **The uniform `MANIFOLD.retract` takes an open right leg wider than the padded left rank.** It raised a `ValueError` about
  padding, for example at a base point with wide open legs made by `UT3BasePoint.from_t3basepoint` with its default padding.
- **`load` takes the name given to `save`.** `x.save('my_t3')` writes `my_t3.npz`, and `load('my_t3')` now finds it. A
  saved `TuckerTensorTrain` or `UniformTuckerTensorTrain` records its class, and loading it as another says so.
- **`T3Tangent.from_vector` and `T3Cotangent.from_vector` copy the vector**, as `TuckerTensorTrain.from_vector` does; the
  coordinates were views of it.
- **`TuckerTensorTrain.segment` follows Python's slices at both ends.** A start further back than the first mode gave an
  empty piece or an error; a slice of no mode now raises a `ValueError` that names it.
- **`safety.safe` checks its tolerances**, as `set_default_safety` does: `safe(None, None)` is unsafe mode, and one `None`
  raises at once instead of at the first check.
- **The uniform `rank_adjustment_sweep` keeps the tensor on any input.** It could change the tensor when a rank was
  redundant from the side opposite to the sweep, for example `'left_to_right'` after a capped `t3svd`. Its ranks are
  now those of the ragged sweep. It also accepts a boundary leg of size greater than 1, which it refused.
- **`rank_adjustment_sweep(sharing=)` reduces a Tucker rank larger than its mode**, as its docstring said.
- **Uniform objects padded to different mode widths project and transport.** `MANIFOLD.transport(v, frame)` and
  `MANIFOLD.project_ambient(frame, z)` on the uniform layer (backend: `utv_project_ut3_onto_tangent_space`) failed with a numpy
  broadcasting error when `v` or `z` was padded to another mode width `N` than `frame`, for example a frame made with
  `from_t3frame(frame, N=...)`. A padded width is not part of what the objects are: the result is now that of the ragged layer.
- **A stack of scalars scales or shifts each T3 of a stack.** `x * s`, `s * x`, `x / s`, `x + s` and `x - s` on a
  stacked `TuckerTensorTrain`, `x * s`, `s * x` and `x / s` on a `UniformTuckerTensorTrain`, and the backend
  `t3_scale`, `t3_plus_scalar` and `ut3_scale` take `s` of shape `()` or of the stack shape `C`; a stack lines up
  with the stack axes (`(x * s).to_dense() == s[:, None, None, None] * x.to_dense()` for one stack axis and three
  modes). An `s` of shape `C` used to raise numpy's broadcasting error, or, where the stack's size equalled the
  last mode's (the padded mode width on the uniform layer), to return a wrong tensor silently. An `s` of shape
  `C+(1, 1)` is refused. With a numpy array on the left, `s * x` used to return an object array of T3s; the two
  classes now opt out of numpy's operators (`__array_ufunc__ = None`), so it is `x * s`, and `X * x` with a dense
  `X` is the dense product.
- **Converting to the uniform layout no longer truncates.** `UniformTuckerTensorTrain.from_t3(x, n=, r=)` (and the
  backend `t3_to_ut3`, which also took `N=`) sliced the cores when a padded size was below the ranks, silently
  returning another tensor. Every ragged-to-uniform converter that takes padded sizes (`from_t3`, `from_t3weights`,
  `from_t3frame`, `from_t3variations`, `from_t3frameweights`, `from_t3tangent` and their backend functions) now
  raises `ValueError` naming the size, its value and its minimum. To lower ranks on purpose, use
  `TuckerTensorTrain.resize` or `t3svd` first.

## [2026.5.0] — 2026-11-15

Three headlines. **The store rename** (breaking): the frame stores `up` and `down` swap names, so that a store is
named for the side of its edge that its cores occupy, as `left` and `right` always were. Some names keep their
spelling and now mean the other store, so stale code need not raise. Every number is bit-identical; names, letters
and messages change. Upgrade notes: `docs/release_notes.md`, "Upgrading from 2026.4.0". **Phase timing for
`newton_cg`** (`timing=True`): each row's wall time split into phases (the local model's build, the gradient, CG,
the trials, the callback, the rest), with jax's compile wait beside each, at a cost within the run-to-run noise
(user guide: `docs/fitting_and_optimization.md` §4.13). **Starting with Gauss-Newton and switching to the exact
Hessian** (`hessian='switch'`): `newton_cg` switches for good once the exact model has predicted the objective
clearly better on consecutive steps (§4.14). Both additions are opt-in; no default changes.

**Measured** (the switch; A100, the uniform layer under `use_jit` in x64, `gtol_rel=1e-3` on the default `'zero'`
reference, at most 300 Newton steps a level, the Darcy rank-continuation ladder of the downstream T3Polynomial
project, 2026-11-14). On 10 points × 100 directions (six levels to rank 24) from the library's own start frame, the
switch took 223 Newton steps and 6,303 CG iterations in 177 s (net of compile and display), against 267 / 10,751 /
275 s for `hessian='exact'` and 1,625 / 24,682 / 427 s for Gauss-Newton with the line search (the default), which
stopped at the step cap on 4 of the 6 levels; in Gauss-Newton apply-equivalents at measured cost, 19,794 against
33,309 and 24,682. It switched on every level after 5–8 Gauss-Newton steps, its tracking took 3 % of its time, and
at the level the validation error selected its errors were no worse than Gauss-Newton's. The same pair on a laptop
CPU agreed: 219 against 277 Newton steps, 13,068 against 16,777 s. **It is not a uniform win:** restarted from the
aligned frame (`padded_from`), the exact Hessian took 231 Newton steps to the switch's 303, and at 20 points × 1000
directions (eleven levels, inner TT rank to 50) the two were even at both starts (switch / exact 287 / 291 Newton
from the library start, 308 / 288 from the aligned), with the same best test error.

### Changed — breaking

- **The frame stores `up` and `down` have swapped names: a name that kept its spelling now means the other store.**
  These are listed first because nothing catches them: they need not raise, and when one does the message does not
  name the width. Same spelling, other store:
  - `up_ranks` / `down_ranks` (`T3Frame`, `T3FrameWeights`, `UT3Frame`, `UT3Variations`, `UT3FrameWeights`);
  - `T3FrameWeights.up_weights` / `down_weights`, `UT3FrameWeights.up_weight_supercore` / `down_weight_supercore`,
    `UT3FrameMasks.up_mask` / `down_mask` and `UT3VariationsMasks.variations_up_mask` / `variations_down_mask`
    (dataclass fields, so also constructor and `dataclasses.replace` keywords);
  - the `up_ranks=` / `down_ranks=` keywords of `ranks.frame_has_minimal_ranks` and `ufv_masking.ufv_make_frame_masks`;
  - the width properties `nU` / `nD` (`UT3Frame`, `UT3Variations`, `UT3FrameWeights`) and the width keywords `nU=` /
    `nD=` (`UT3Frame.from_t3frame`, `UT3Variations.from_t3variations`, `UT3FrameWeights.from_t3frameweights`,
    `UT3Tangent.from_t3tangent`, `ufv_conversions.t3frame_to_ut3frame`, `t3variations_to_ut3variations`,
    `t3frameweights_to_ut3frameweights`, `ufv_masking.ufv_make_frame_masks`). `nD` is now the down store's width
    (the Tucker factors' rows) and `nU` the up store's (the TT-shaped cores' mode leg).

  At a minimal frame both stores have the same ranks, so stale code returns plausible numbers and is wrong only at
  slack. A stale width keyword pads the other store; it raises only when the swapped width is below that store's
  ranks, and then from inside numpy (`index can't contain negative values`). The new meaning: the **up** store is the
  TT-shaped cores above each Tucker edge (up-orthogonal, built by `up_orthogonalize_tt_cores`), the **down** store
  the orthonormal Tucker factors below it (down-orthogonal, `down_orthogonalize_tucker_cores`). In 2026.4.0 the two
  words named the direction the cores' edges point, which is the other way round and disagreed with those method
  names. Not aliased, as for `GaussNewtonModel` in 2026.3.0: a meaning swap cannot be aliased.
- **Renamed, so stale code raises** (`AttributeError` or `TypeError`): `T3Frame.up_tucker_cores` →
  `down_tucker_cores` and `T3Frame.down_tt_cores` → `up_tt_cores` (dataclass fields, so also constructor and
  `dataclasses.replace` keywords); `UT3Frame.up_tucker_supercore` → `down_tucker_supercore` and
  `UT3Frame.down_tt_supercore` → `up_tt_supercore`; the backend keywords `up_tucker_cores[_dot]=` →
  `down_tucker_cores[_dot]=` (`probing.compute_xi`, `compute_deta_tilde`, `compute_deta_tilde_tangent`;
  `sampling_derivatives.compute_deta_tilde_jets`, `compute_deta_tilde_tangent_jets`) and `down_tt_cores[_dot]=` →
  `up_tt_cores[_dot]=` (`probing.compute_eta`, `compute_sigma`, `compute_tau`, `compute_dxi_tilde`,
  `compute_dxi_tilde_tangent`; `sampling_derivatives.compute_sigma_jets`, `compute_tau_jets`, `compute_dxi_tilde_jets`,
  `compute_dxi_tilde_tangent_jets`).
- **`update` takes a tuple of single store letters in the new meaning** (`T3Tangent.align_padded`,
  `UT3Tangent.align_padded`, `padded_frames.tv_align_padded_frame`, `uniform_padded_frames.utv_align_padded_frame`):
  `'D'` down, `'U'` up, `'L'` left, `'R'` right, any order, default `('D', 'U', 'L', 'R')`; the two-colour passes are
  `('D', 'L')`, then `('U', 'R')`. Convert a 2026.4.0 string letter by letter (`'U'` → `'D'`, `'O'` → `'U'`, `'L'`
  and `'R'` kept) and split it: `'ULRO'` → `('D', 'U', 'L', 'R')`, `'UL'` → `('D', 'L')`, `'RO'` → `('U', 'R')`.
  Every `str` raises:

  ```
  ValueError: update must be a non-empty tuple of the store letters 'D', 'U', 'L', 'R' without repeats (D down, U up, L left, R right), e.g. ('D', 'L'); got 'ULRO'; that is the 2026.4.0 form, whose 'U' was the Tucker store (now 'D') and 'O' the TT-shaped store (now 'U'): swap each letter and pass a tuple, e.g. 'UL' -> ('D', 'L'), not ('U', 'L'), which now means up and left
  ```

  A tuple or list of the old letters, which 2026.4.0 also accepted, raises only if it holds `'O'`; otherwise it runs
  with the new meaning: `('U', 'L')` now updates the up and left stores.
- **Migrate in one pass.** Two `sed` passes undo each other. Swap every name at once, longest first, and only these
  (never a `*_orthogonalize_*` or `*_svd*` name, whose words are unchanged):

  ```python
  import re
  SWAP = {'up_tucker_cores': 'down_tucker_cores', 'down_tt_cores': 'up_tt_cores',
          'up_tucker_cores_dot': 'down_tucker_cores_dot', 'down_tt_cores_dot': 'up_tt_cores_dot',
          'up_tucker_supercore': 'down_tucker_supercore', 'down_tt_supercore': 'up_tt_supercore',
          'up_ranks': 'down_ranks', 'down_ranks': 'up_ranks',
          'up_weights': 'down_weights', 'down_weights': 'up_weights',
          'up_weight_supercore': 'down_weight_supercore', 'down_weight_supercore': 'up_weight_supercore',
          'up_mask': 'down_mask', 'down_mask': 'up_mask',
          'variations_up_mask': 'variations_down_mask', 'variations_down_mask': 'variations_up_mask',
          'nU': 'nD', 'nD': 'nU'}
  pattern = re.compile(r'\b(' + '|'.join(sorted(SWAP, key=len, reverse=True)) + r')\b')
  source = pattern.sub(lambda m: SWAP[m.group(1)], source)    # then review the nU/nD hits: they may be your own names
  ```

  `\b` treats `_` as a word character, so `up_mask` does not match inside `variations_up_mask`, nor `up_tucker_cores`
  inside `up_tucker_cores_dot` (hence its own entry). `rL` and `rR` are unchanged. The `update` strings need the hand
  edit above.
- **What does not change.** Positions: `T3Frame.data` and every rank, mask, weight and uniform tuple keep their order,
  which now reads `(down, up, left, right)`, so `up, down, left, right = frame.data` keeps working (rename the locals
  to read right), and so do positional width calls (`UT3Frame.from_t3frame(F, N, 7, 5)`). Saved files load
  unchanged (`save`/`load` key arrays by position). Every number is bit-identical, seeded `padded_seed` /
  `cone_seed` streams included. The orthogonalization and SVD method names (`down_orthogonalize_tucker_cores`,
  `up_orthogonalize_tt_cores`, `up_svd`, …), every optimizer keyword, and every other public name are unchanged.
- **Text only:** the reprs (`T3Frame(… down_ranks=…, up_ranks=…)`, `UT3Frame(… nD=…, nU=…)`) and every error message
  that names a store use the new words.

### Changed

- **Letters in the docs, docstrings and math notes.** Diagrams, equations and shape comments write the stores `D`,
  `U`, `L`, `R` with widths `nD`, `nU`, `rL`, `rR` (`docs/frame_variations.md`, "Four rank stores"); a T3's own cores
  `B`, `G` (the corewise frame is `(B, G, G, G)`: `B` substituted for `D`, `G` for `U`, `L`, `R`); a
  variation-shaped array `V` or `H` by its shape, whatever computed it (e.g. the transposes' outputs `V_tilde`,
  `H_tilde`); the jet shift `sh` / `shᵀ` (was `D` / `U`; the functions `_shift_down` / `_shift_up` keep their names);
  the derivative an upright `d` (`dΦ`); edge variables' travel directions with `-ward` (`upward`, `adjoint-upward`),
  so a bare up or down always names a store. All six math notes are converted, the T4S-notation ones included; each
  states the correspondence once: T4S writes U, O, P, Q for our D, U, L, R; its δU is our V (`tucker_variations`),
  its δG our H (`tt_variations`). Docs and changelog entries before 2026.5.0 wrote `U` for the Tucker factor and `O`
  for the TT-shaped core.

### Fixed

- **The verbose display names the `'cone'` reference.** A converged `newton_cg` row with `g0_reference='cone'` ended
  "converged (‖g‖ ≤ gtol·‖g₀‖)", naming no reference; it now ends "…, g₀ = cone (aligned zero tensor))", as the other
  references do.
- **Messages.** Eight runtime error messages no longer end with an internal review code, and the ones that named a
  "sample stack" or an "A-block" now say probe stack and old block, the words the docs use (`docs/glossary.md`).

### Added

- **Phase timing for `newton_cg`: `timing=True`** (keyword-only, after `cone_seed`; backend and frontend, which
  forwards it only when set). Each history row's `wall_time` window is split into phases: the local model's build
  (`frame`, `sweep`, `companion`, `residual`, `curvature`), `gradient`, row 0's `reference`, `cg`, `forms`, every
  trial's `trial_retraction` and `trial_objective`, the previous row's callback and a `remainder`; on a jax run each
  phase also carries jax's compile wait (from `jax.monitoring`; `None` on numpy and on jax 0.4.30, which cannot
  unregister a listener). The run's one-offs are recorded too: the setup, `padded_from`'s alignment, the seconds per
  pass of the alignment and of the `'cone'` reference, the last callback. It changes no number: `x` and every other
  `stats` field are bitwise the untimed run's, the `wall_time` clock readings aside. With `timing=False` (the
  default) nothing is read or synchronized and every output, the display included, is the untimed run's (clock
  readings aside). User guide: `docs/fitting_and_optimization.md` §4.13.
  - `NewtonInfo.timing`: a `NewtonTiming` per row (`window`, `seconds` and `compile_seconds` as `PhaseSeconds`,
    `trials`, `accepted_retraction`; row 0 adds the one-offs), `None` when off; not a history field. Both records are
    in `backend.optimizers`. (`PhaseSeconds.tracking` times the `hessian='switch'` tracking product, below.)
  - `stats['timing']`, a plain dict: `total`, `setup`, `alignment`, `alignment_passes`, `reference_passes`,
    `last_callback`, `phases`, `compile`, `cg_per_iteration`, `rows`; `total` is the sum of the setup, the alignment,
    the rows' windows and the last callback.
  - The display (`verbose=True`, `backend.optimizer_display.make_newton_display`): a `time` line under each timed
    row's header and a closing table after the run's last row.
  - The geometry members `aligned_padded_frame(..., timing=False)`, ragged and uniform: `timing=True` adds a third
    element, the seconds per pass (`None` under the uniform whole-loop jit). The optimizers pass `timing` only to a
    member whose signature names it, so a custom member without it keeps working.
  - `backend.common.tree_block_until_ready(tree)`: wait for every jax array in a pytree (a no-op without one).
  - **Cost.** Every phase waits for its results, which serializes a jax run. Measured on a laptop CPU (AMD Ryzen 7
    3700U; numpy 2.4, jax 0.10.2 in x64), timing on against off differed by −4 % to +2 % on numpy, eager jax and
    `use_jit`, ragged and uniform, at d = 3 and d = 6: within the run-to-run noise. On an A100 GPU the same cases and
    a downstream level differed by −1.4 % to +3.1 %, also within the noise.
- **Starting with Gauss-Newton and switching to the exact Hessian: `newton_cg(hessian='switch')`** (backend and
  frontend). The run starts with Gauss-Newton and switches to the exact Hessian for good once the exact model has
  predicted the objective clearly better: after each countable step (the full model step taken: an accepted
  trust-region trial, or an Armijo step with `α = 1`), one curvature product gives the exact model's miss
  `e_N = |Δf − m_N(s)|` beside Gauss-Newton's `e_GN = |Δf − m_GN(s)|`, and `switch_k` consecutive steps with
  `e_N < switch_tau·e_GN` switch, from the next point on (defaults: four times better, twice running). A miss, a
  rejected trust-region trial, a line-search backtrack, the `−g` fallback, a step forced by
  `on_line_search_failure='accept'`, or two errors at the objective's rounding level (`1000·ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|)`,
  `ε` the residual dtype's) resets the count. The default step control is the trust region, whose radius carries
  across the switch; each call starts in Gauss-Newton. Before the switch the run is the Gauss-Newton run with the
  same step control, step for step; after it, the exact run resumed at that point. The rule comes from the
  maintainer's nicks-optimizers (https://github.com/NickAlger/nicks-optimizers). User guide:
  `docs/fitting_and_optimization.md` §4.14.
  - Four keyword-only options after `timing`, each `None` by default and a structural error without
    `hessian='switch'`: `switch_tau` (`0.25`; in `[0, 1)`; `0` tracks and never switches), `switch_k` (`2`; an int
    `≥ 0`; `0` is exact from iteration 0), `switch_cg_forcing_power` (`1.0`, the forcing power from the switch on;
    `cg_forcing_power` stays the Gauss-Newton phase's) and `switch_track` (`'countable'`, or `'all'`: the product on
    every Gauss-Newton-phase step, the non-countable ones reported but never counted). An option the run would not
    read raises too (`switch_tau` or `switch_track` with `switch_k=0`; `switch_k` or `switch_cg_forcing_power` with
    `switch_tau=0`).
  - The rows: `NewtonInfo.hessian` is now the row's model (`'gauss_newton'` or `'exact'`; the run's mode, as before,
    outside switch mode). Five new fields, `switch_e_gn`, `switch_pKp`, `switch_e_n`, `switch_count` and
    `switch_fired`, are `None` outside switch mode and in `stats['history']` only in switch mode. On a
    Gauss-Newton-phase row `lm` is the Gauss-Newton view of the point's exact-mode build, and the row equals the pure
    Gauss-Newton run's row apart from the `switch_*` fields and `wall_time`.
  - `stats`, in switch mode only: `hessian` (`'switch'`), `switch_track` and `switched_at` (the index of the first
    row whose model is exact; `None` if the switch never fired).
  - The display: each Gauss-Newton-phase step row's header ends with `sw <e_N/e_GN> ×<count>`, the switching row
    with `⇒ exact`. With `timing=True` the tracking product is the `tracking` phase (the `track` cell).
  - `least_squares_problem(hessian='switch')` sizes `chunk_size='auto'` as `'exact'`. `Problem.local_model` and the
    `fitting` `*_model` factories keep their two modes (a model has one Hessian).
  - Cost: each Gauss-Newton-phase point is built once, in exact mode (one misfit transpose, as in either pure mode,
    plus the curvature data), and each tracked step adds one curvature product; under `use_jit` CG compiles at most
    two programs per call, the Gauss-Newton one shared with a pure Gauss-Newton run. With `hessian` other than
    `'switch'` every run is bitwise unchanged.
  - Messages: the invalid-`hessian` messages of `newton_cg` and `least_squares_problem` list `'switch'`, and
    `newton_cg`'s `curvature_damping` with Gauss-Newton now reads "... only meaningful with hessian='exact' or
    'switch'".

## [2026.4.0] — 2026-11-10

The headline is **the aligned padded frame**: after a zero-padded rank increase, `newton_cg` can start from a frame
whose new directions are aligned with the misfit gradient (`padded_from=x_old`), and measure its relative stop
against the gradient norm at the zero tensor on such a frame (`g0_reference='cone'`). The frame twins behind them
are public on both layers. All of it is opt-in; no default changes. User guide: `docs/aligned_padded_frame.md`;
mathematics: the math note `docs/padded_frame_cone.pdf` (source `docs/padded_frame_cone.tex`). Upgrade notes:
`docs/release_notes.md`, "Upgrading from 2026.3.0".

**Measured** (A100, exact Hessian, `gtol_rel=1e-3`, the Darcy rank-continuation ladder of the downstream
T3Polynomial project, 2026-11-10). On 10 points × 100 directions (six levels), the Newton totals were 254 for the
library's own start frame with the `'zero'` reference, 119 with `'cone'`, 110 for the hint-free padded start with
`'cone'` and 115 for the aligned start with `'cone'`; CG totals 10,175 / 2,610 / 2,576 / 1,839. The reference, not
the start, halves Newton: `'cone'` was 20–100× larger than `'zero'` there, so the same `gtol_rel` stops at a larger
`‖g‖`, with best test errors within 4 % (p50 0.0607–0.0631). Within `'cone'`, the aligned start took about 30 % fewer
CG iterations than either other start, mostly at levels 3–5. At 20 points × 1000 directions (eleven levels, the same
reference), the aligned start took 166 Newton / 4,130 CG against the hint-free start's 191 / 4,719, with identical
test error; a library-start run from 2026-11-01 (zero-type reference, another card) took 167 / 4,688. **Every
alignment stopped on the 10-pass cap, never on `tol=0.05`** (last movements 0.27–0.43): in practice
`padded_max_passes` is the knob that sets the alignment's cost.

### Added

- **`newton_cg(..., start_frame=, padded_from=)`**, keyword-only. `start_frame=F` linearizes iteration 0 at a frame
  of `x0` that you built (checked structurally always; orthonormal and representing `x0` in safe mode).
  `padded_from=x_old` builds iteration 0's frame by aligning `x0`'s new directions with the misfit gradient, where
  `x0` is `x_old` zero-padded; options `padded_oversampling`, `padded_oversampled_passes`, `padded_max_passes`,
  `padded_tol`, `padded_alternate`, `padded_seed`. `padded_max_passes=0` is the cheap hint-free start.
  `stats['start_frame']` (`'given'` / `'padded'`) and `stats['start_movements']` record it. Manifold geometries only.
- **`g0_reference='cone'`** for `newton_cg` and `gradient_descent`: the gradient norm at the zero tensor of `x0`'s
  ranks on the frame aligned with the data gradient there, like-for-like with the gradient norms the stop compares
  (use it with `gtol_rel` near `1e-4`). Options `cone_oversampling`, `cone_oversampled_passes`, `cone_max_passes`,
  `cone_tol`, `cone_alternate`, `cone_seed`; `stats['cone_movements']` records the passes. `cone_max_passes=0` is
  the zero tensor's hint-free start, which is a different frame from `'zero'`'s.
- **The frame twins**, ragged and uniform:
  - `T3Frame.padded(x_old, tucker_ranks, tt_ranks, sharing=None, seed=0)` / `UT3Frame.padded(...)`: the hint-free
    padded frame (`x_old`'s frame in the leading slots, Gaussian slot-indexed seeds completing the new ones; the
    uniform twin returns the block layout and its split);
  - `frame_variations_format.fv_aligned_padded_frame(x_old, tucker_ranks, tt_ranks, hint, ...)` /
    `uniform_frame_variations_format.ufv_aligned_padded_frame(...)`: the aligned padded frame for any hint (a T3 or a
    dense array, or a custom `project`), and the movement of every pass; the uniform twin returns the frame at a
    level's widths;
  - `T3Tangent.align_padded(...)` / `UT3Tangent.align_padded(...)`: one alignment pass (`update` selects the stores;
    `'UL'` / `'RO'` are the two colours).
- **The schedule** of the loops: oversampled passes (`oversampling=5` for `oversampled_passes=2`), one truncating
  pass, then two-colour `('UL', 'RO')` pairs; the loop stops after a pair whose two movements are both below `tol`
  (never on the truncating pass; a NaN movement never stops it), or at `max_passes` (default 10) in all.
- **`use_jit`** on the loops and on `padded_start`: a memoized jitted step inside the host loop (ragged) or the whole
  loop as one `jax.jit` program (uniform). `newton_cg`'s own `use_jit` governs the alignment too. With jax inputs
  pass `use_jit=True`: eager jax compiles every op of a new structure (about 22 s on the first step at d = 4) and
  adds thousands of process memory mappings per alignment.
- **`Problem.local_model(..., frame=F)`** and **`backend.optimizers.padded_start(problem, x0, x_old, ...)`**: a
  problem's aligned frame without Newton, and a local model at it, for custom optimizers.
- `TuckerTensorTrain.oversampled_ranks(p, sharing=None)` / `UniformTuckerTensorTrain.oversampled_ranks(...)` and
  `backend.ranks.oversampled_ranks`: `+p` on every rank, structurally minimal, never below the input.
- Backend: the modules `backend.padded_frames` (`fv_empty_frame`, `fv_padded_frame`, `tv_align_padded_frame`,
  `fv_aligned_padded_frame`, the `ALIGN_*` defaults) and `backend.uniform_padded_frames` (`ufv_empty_frame`,
  `ufv_padded_frame`, `utv_align_padded_frame`, `ufv_compact_frame`, `ufv_aligned_padded_frame`);
  `backend.linalg.pinned_completion`, `pinned_leading_columns` and `pad_safe_pinned_completion`;
  `backend.ufv_masking.ufv_frame_widths`; the optional geometry members `with_frame`, `require_frame_structure` and
  `aligned_padded_frame` on the manifold geometries (the `Geometry` protocol documents them).

### Changed

- No existing behaviour changes. The default Newton reference stays `'zero'`, `fv_zero_point_frame` is unchanged, and
  a `newton_cg` call without the new keywords returns bit-identical `stats`.
- Tests: a dispatch row (numpy in, numpy out; jax in, jax out; under `jax.jit` where jittable) for every new public
  function, host loops included; `tests/test_import_graph.py` keeps the backend import graph acyclic; the heavy
  jax dispatch tests release their compiled programs (`jax.clear_caches()`), so parallel workers stay under the
  process memory-map limit.
- CI: the py3.9 floor job is pinned to `ubuntu-24.04` (`ubuntu-latest` moved to 26.04, where `setup-python` has no
  3.9 build).

### Removed

- None released. (A template-signature `fv_operations.fv_padded_frame` existed during development and never shipped.)

### Known limitations

- The hint-free start is a function of the old frame's representation, slot signs included: the ragged and uniform
  starts of one point differ, and a start can differ across BLAS builds. The aligned frame is
  representation-independent up to `tol`.
- At a fixed point, every store's completion spans the leading new directions of its own content, given the other
  stores' completions, so one more pass moves nothing. The completions are then a stationary point of the captured hint
  energy `‖Π_{T(F)} hint‖²` (proved for matrices, measured on T3s) but generally not a maximum of it: rotating one
  store's completion alone never lowers that energy and generically raises it at second order. In measurements on small
  trees, they are a strict local maximum of the cone merit, one of many. The one reached depends on the start and the
  schedule. The cone merit is the share of the hint's normal part that the new directions represent on one side of every
  edge; its best value does not depend on which side.
- The uniform movement record is NaN after the last pass and cannot tell a NaN movement from an unrun pass.

## [2026.3.0] — 2026-10-29

The headline is **the exact Riemannian Hessian for `newton_cg`** (`hessian='exact'`): the Gauss-Newton term
plus the manifold's curvature, under a Steihaug–Toint trust region — the superlinear Newton tail on a
nonzero-residual fit, for every sampling kind on every geometry and representation. It comes with a
breaking-release groundwork: a zero-tensor default for the Newton reference, new `stats` keys, a public
problem constructor, the `GaussNewtonModel` → `LocalModel` rename, clean uniform padding, and recurrence
jet kernels. The mathematics -- the lift, the two-hole sweep, the canonical zero-point frame, the trust region
and their verification -- is written up in the math note `docs/exact_hessian_two_hole.pdf` (source
`docs/exact_hessian_two_hole.tex`). Upgrade notes: `docs/release_notes.md`, "Upgrading from 2026.2.0".

### Changed — breaking

- **`fitting.GaussNewtonModel` is renamed `fitting.LocalModel`** (also `t3toolbox.LocalModel`), mirroring
  the backend class it wraps, `backend.optimizers.LocalModel`. It is **not aliased** -- the old name is
  gone, as `UniformGaussNewtonModel` went in 2026.2.0 -- so a breaking release breaks loudly once rather
  than carrying two names. The six `*_model` factories keep their names, and the rename leaves the class's
  methods and fields as they were (the exact mode adds to them, under Added).
- **The default Newton reference is the zero tensor of the level's ranks, on the manifold geometries.**
  `newton_cg`'s relative stop `‖g‖ ≤ gtol_rel·‖g₀‖` and its CG forcing term, and `gradient_descent`'s
  stop, used the warm-start `‖g(x0)‖` as `‖g₀‖`. After a zero-padded continuation restart that gradient
  is deflated, so the stop was unreachable at the default `gtol_rel` and every level ran to its cap. Now
  `g0_reference=None` means the geometry's own reference: on `MANIFOLD` / `UNIFORM_MANIFOLD` and their
  shared wrappers, the gradient norm at the zero tensor of `x0`'s ranks; on the corewise geometries (where
  the zero cores are a critical point) the warm start, as before. The reference is evaluated at a
  canonical zero-point frame (under Added), so it is a deterministic convention good to an O(1) factor, the
  same on the ragged and uniform layers, and nested across continuation levels. It moves every manifold
  stop by an O(1) factor relative to 2026.2.0, **zero starts included** (the old reference sat at the
  start's LAPACK completion). Pass `g0_reference='warm_start'` to keep the old reference; the explicit
  `g0norm_newton` / `g0norm_cg` overrides still win. The downstream measurement behind the change
  (T3Polynomial, 30 Newton iterations per continuation level):

  | level | dof | `‖g₀‖` at the zero tensor | warm start / zero |
  |---|---|---|---|
  | 1 | 417 | 10.0 | 1.03 |
  | 3 | 1617 | 14.4 | 0.37 |
  | 5 | 4609 | 17.7 | 0.21 |
  | 7 | 10545 | 22.2 | 0.13 |
  | 9 | 17917 | 27.3 | 0.053 |

  The zero reference also tightens the CG forcing term (~2× more CG work per step at high rank there, for
  the same accuracy). Continuation loops that carried `stats['history'][0]['gnorm']` into `g0norm_newton`
  can drop that bookkeeping.
- **`newton_cg`'s `stats['newton']` is replaced** by `stats['newton_steps']` (the same count: CG solves),
  `stats['newton_accepted']` (steps taken: `newton_steps` minus the rejections -- an Armijo-exhausted step
  under `on_line_search_failure='stop'`, or a rejected trust-region trial) and `stats['stop_reason']`
  (`'gradient'` / `'max_newton'` / `'line_search'`, and with the trust region `'objective_floor'` /
  `'trust_region_floor'`). It is removed, not aliased: it overloaded "solves" and "steps".
- **A non-positive `g0norm_newton` / `g0norm_cg` raises `ValueError`.** `0.0` used to crash with a
  `ZeroDivisionError` in the forcing term.
- **The private `optimizers._setup` is removed**, replaced by the public `optimizers.least_squares_problem`
  (under Added), which takes the same arguments (plus `hessian`, the mode the problem will be solved in)
  and returns a named `LeastSquaresSetup` rather than a 3-tuple. Not aliased.
- **`optimizers.newton_cg` no longer takes `**kwargs`.** Its options are explicit keywords --
  `max_newton`, `gtol_rel`, `cg_maxiter`, `c_armijo`, `on_line_search_failure`, `g0_reference`,
  `g0norm_newton`, `g0norm_cg` and `cg_forcing_power`, beside the existing ones, and the exact-Hessian
  options `hessian`, `curvature_damping`, `step_control` and `tr_radius0` (under Added) -- with the
  backend's defaults, so every option is in its signature and its docs. A misspelt option raises
  `TypeError` at the call, before the problem is built (it used to be forwarded, and the backend call
  rejected it after the setup work). Every valid call is unchanged. (`gradient_descent` / `mc_sgd` /
  `adam` still forward `**kwargs`.)
- **Uniform transposes return clean padding.** Every uniform transpose wrapper that holds the frame's or
  the point's masks now re-masks its output, so the padded slots come back as exact zeros instead of the
  raw sweep's garbage (the boundary-bond squash broadcasts the gradient into the padded boundary slots;
  measured up to ~3e12 on a moderate case). That covers the six uniform kinds' `transpose`
  (`backend.uniform_fitting.Uniform*Kind`), the public `utv_{probe,apply,entries}_transpose` and
  `utv_*_derivatives_transpose` (and so `UT3Tangent.*_transpose`), and `ut3_*_corewise_transpose` /
  `ut3_*_corewise_derivatives_transpose` (and so `UniformTuckerTensorTrain.*_corewise_*transpose`). This
  is numerical hygiene, not a change of numerics: the real block is **bit-identical** (one multiply by a
  host mask, which under jit is a folded constant), so every result that honours the equivalence
  contract's "padding is don't-care" is unchanged, and a new consumer -- the CG state included -- no
  longer has to remember to mask on entry. It breaks only code that read the padding. The bare
  `utv_*_transpose_from_sweep` seam halves stay bare by contract; their callers, the kinds, re-mask.
- **Every production jet kernel is now a recurrence or an order scan; the binomial tensor is test-only**
  (`backend.sampling_derivatives`; performance and memory, numerics equal to ~1e-15 relative -- not bitwise,
  the summation order changed). 2026.1.0's move off the dense `trs[t,r,s] = C(t,r)·[r+s=t]` contraction had
  stopped partway: the apply/entries-derivative forward and transpose, the probe transpose's `dx̃i` combine
  and the TT gradient assembly (on every branch -- the W-chunked form only wrapped the dense kernel) still
  contracted `trs` or a slice of it, and the order scans applied `(order+1)²` weight slices. Now an affine
  factor gives a banded two-term recurrence, and a full convolution is an order scan whose binomial weights
  come from a shift recurrence on a carried jet. Measured (CPU, float32 `memory_analysis`, per W-row, uniform,
  unchunked): the TT assembly 4-8× less scratch, `dx̃i` 13-15×, the exact Hessian's two-hole TT assembly
  5-14×; the jitted uniform probe-derivative transpose 4.3× and the two-hole 6.4× less temporary (d=4,
  r=16, order 3, W=2000). Time: the ragged-numpy GN probe-derivative transpose 2.3× faster there, the
  apply-derivative transpose 2×; small jitted uniform problems pay the sequential scans' latency (~1.6× at
  d=5, r=8, W=300). Breaking, for backend callers of the jet kernels:
  - **`trs` arguments are gone.** `compute_mu_jets` / `compute_nu_jets` take `order` in its place (their
    input jets stop at order 1); `compute_eta_jets`, `compute_{sigma,tau,deta}_jets`,
    `compute_{tau,sigma}_tilde_jets`, `compute_dxi_tilde_jets`, `compute_sigma_hat_jets`,
    `assemble_tt_variation_jets`, `compute_{tau,sigma}_tilde_tangent_jets`, `compute_dxi_tilde_tangent_jets`
    and `assemble_tt_tangent_variation_jets` drop it (the order is read off their jets).
  - **`compute_dxi_tilde_jets` / `compute_dxi_tilde_tangent_jets` return only the two rows that are read**:
    `(2,)+W+K+C+(nOi,)` (rows `u = 0, 1`; row 1 is zero at order 0), not `(order+1,)+...`;
    `assemble_tucker_variation_jets` / `assemble_tucker_tangent_variation_jets` take that two-row jet.
  - **Removed** (not aliased): `binomial_combine_tensor` and the dense `*_trs` twins
    (`compute_{mu,nu,eta}_jets_trs`, `compute_{sigma,tau,deta}_jets_trs`, `compute_{tau,sigma}_tilde_jets_trs`,
    `assemble_tt_variation_jets_trs`) -- they are the test suite's reference forms now (`tests/_jet_trs_twins.py`);
    `assemble_tucker_variation_jets_trs` (which contracted no `trs`) is removed too -- it lives on privately as
    `_assemble_tucker_variation_jets_dense`; pass `chunk_size=None` to `assemble_tucker_variation_jets` for the
    unchunked assembly.
  - **`estimate_chunk_size` / `max_chunk_size_within` measure the running program**: the per-row cost is
    now the slope in `chunk_size` of the compiled chunked transpose (and, for `hessian='exact'`, of the
    two-hole) -- the assemblies plus the chunk's slices of their input jets -- where it was one dense kernel
    lowered alone. The answers grow with the smaller cost: rank 128, order 5, a 16 MiB budget gives 195 (was
    2); the balanced policy now admits the whole `W` in the usual case (the assemblies cost less per row
    than the resident jets), so `chunk_size='auto'` fits chunk less or not at all. The measured cost is the
    jax release's own (figures above: current jax): jaxlib 0.4.30 packs the chunk loop into memory the
    earlier stages free, about one jet slice per row (~5-15× less), so its budget chunks are that much larger.

### Changed

- **`SamplingKind` has a sixth operation, `corewise_hessian`**, needed only for the exact Hessian
  (`hessian='exact'`): the derivative of `transpose` along raw core directions. A kind written against the
  five-operation recipe keeps working with the default Gauss-Newton model; `Problem.local_model(...,
  hessian='exact')` (and so `newton_cg` and the `*_model` factories in exact mode) rejects it up front with
  a structural `ValueError` naming the missing operation (the base method carries the stdlib
  `abc.abstractmethod` marker, which the check reads; the class is not an `ABC`, so instantiation is
  unaffected). Every built-in kind and its `Uniform*` twin implements it. Likewise a custom geometry needs
  the four exact-mode members (under Added) only for `hessian='exact'`, and `zero_point_frame` is optional.
- **`NewtonInfo.cg_truncated` excludes trust-region boundary stops**: it is now `(not cg_converged) and (not
  cg_ok) and (not cg_boundary)` -- a Steihaug stop on nonpositive curvature is a boundary step, not a
  truncation -- and `cg_converged` is `False` on a boundary stop, so a row's CG outcome is exactly one of
  converged / boundary / truncated / the cap. With the default line search there is no boundary, so both
  are unchanged there.
- **Display only, numerics unchanged:** the `verbose=True` / `make_newton_display` converged line names its
  reference -- `converged (‖g‖ ≤ gtol·‖g₀‖, g₀ = zero tensor)` / `warm start` / `override` (a hand-built
  `NewtonInfo` row with no reference kind prints exactly as before) -- and a run's last row names its stop
  when that is not the gradient test (`| stop: max_newton`, `line_search`, `objective_floor`,
  `trust_region_floor`). The Gauss-Newton line-search rows are otherwise byte-identical.
- **The backend's private CG `_cg_solve` returns a 5-tuple** `(p, iters, resid², ok, boundary)` and takes a
  trailing `radius` (default `inf`: the plain CG, bit for bit). Internal, listed for scripts that called it.
- **Bit-identical refactors** the exact Hessian reuses: `backend.sharing.fv_shared_frame_data` takes its
  centers from the new `fv_operations.fv_center_factors`; `backend.tv_operations.tv_project_t3_onto_tangent_space`
  gauges the shared T3-to-T3 kernel `t3_linalg.t3_inner_product_corewise_transpose`; the shared manifold's
  tied projection and retraction share the filtered solve with the tied lift; the ragged
  `t3_precompute_inner_product_sweep` / `t3_inner_product_corewise_hessian_from_sweep` are polymorphic over
  supercores (`d`-prefixed contractions).

### Fixed

- **The safe-mode gauge check no longer rejects a near-cancelling difference of gauged tangents.**
  `MANIFOLD.norm` / `inner` (and the uniform twins) measured `a - b` against its own norm, so the
  finite-difference check of a Hessian, `MANIFOLD.norm(H_fd - hessian(p))` with the two agreeing to `1e-8`,
  raised on each operand's `1e-16` roundoff gauge violation. A tangent built by `+` / `-` / scalar `*` /
  `stack_tangents` is now measured against its operands' scale (`max(‖a‖, ‖b‖)`, `|c|·‖a‖`, per stack
  element, recursively) as a floor under its own norm, so the check is never stricter than before; a tangent
  computed directly (a projection, a gradient) keeps the self-relative check, and one ungauged in its own
  right still fails when checked itself. The scale is recorded only in safe mode, eagerly, and is not jax
  pytree state, so a jit round-trip measures self-relative again. Its limit, documented: dividing a
  finite-difference quotient by its step divides the recorded scale too, so to certify a computed tangent's
  gauge, check that tangent itself. Backend: `tv_gauge_residual` / `utv_gauge_residual` take `scale=`
  (default `None`: unchanged, bitwise). `docs/numerical_contracts.md`.
- **Jet outputs keep their inputs' dtype.** Each jet kernel (the `*_derivatives` forwards, transposes and the
  two-hole) now preserves float32, under `jax_enable_x64` and on numpy alike. Their scan inits (the order-0
  ones, the zero boundary jets, the adjoint zeros, the inner-scan accumulators, the entries one-hots) were
  built in the default dtype and promoted every float32 jet to float64 -- 2026.2.0 did the same. A float32
  *fit* can still come back float64 (every manifold fit does): the frame build
  (`t3_orthogonal_representations`), the plain `probe` / `apply` / `entries` ops and a few uniform paddings
  still build default-dtype arrays upstream of the kernels (recorded in the deferred ledger for a follow-up).
- **Uniform tangent stacks reach the local model.** A uniform kind's `forward` (hence a Gauss-Newton or exact
  `hvp`), the uniform geometries' `project` and `inner`, and the uniform `fitting.LocalModel`'s
  actions took a `K`-stacked trial tangent's coordinates (a stack of tangents at one frame) with the frame's
  `C`-stacked masks and failed in a reshape; the masks are now broadcast over `K`, as the ragged layer and the
  uniform transposes already did. The uniform geometries' `inner` keeps the whole `K + C` stack per element, as
  the ragged twin (it kept only `|C|` leading axes -- `K`'s, on a stacked pair -- unreachable until now).
- **A uniform `fitting.LocalModel` keeps its static structure out of the traced leaves.** Its jax flatten
  traced the frame sweep's mode sizes (Python ints) as leaves, so under `jit` they became tracers; it now
  partitions them into the treedef like the backend `LocalModel` (`backend.common.partition_static`).
- **The uniform tied projection's padding is exactly zero.** `backend.sharing.ufv_share_tucker_variations` (the
  shared uniform manifold's `project`) left roundoff (~1e-16 relative) in the padded rows of the group modes'
  Tucker variations -- the companion SVD's `U_M` is not exactly zero there -- so its output was not masked-clean
  as documented; it is now re-masked. The real blocks, and every fit, are unchanged bit for bit.
- **`estimate_chunk_size` / `max_chunk_size_within` no longer warn on a float64 `dtype` with x64 off.** jax
  truncated the requested float64 to float32 with a `UserWarning` on every lowering (so `chunk_size='auto'`
  warned for every numpy-float64 uniform fit); the measurement now requests the canonical dtype itself --
  the same float32 program, the same answer, silently.

### Added

- **The exact Riemannian Hessian** -- `hessian='gauss_newton' | 'exact'` (case-insensitive; Gauss-Newton
  stays the default) on `newton_cg` (frontend and backend), the six `fitting.*_model` factories and the
  backend `Problem.local_model(x, sample, data, hessian, curvature_damping)`. An exact model's Hessian action
  is `Π[𝒥ᵀω²𝒥Πp + Lᵀ(K_{Aᵀω²r} − K_{grad f})LΠp] (+ H_R p)` -- the Gauss-Newton term plus the Weingarten
  curvature (Absil, Mahony & Trumpf 2013), through the lift `L` from gauged coordinates to raw core
  directions, the kind's `corewise_hessian` at the weighted residual and the inner product's two-hole at the
  misfit gradient -- equal to the second derivative of the objective along the T3-SVD retraction (second
  order on a minimal, numerically full-rank frame); on a corewise geometry it is the plain Hessian of
  `f ∘ Φ` in the cores. It runs for **every sampling kind** (`apply`, `entries`, `probe` and their
  `*_derivatives`), on **every geometry and representation** -- `MANIFOLD` / `COREWISE`, `UNIFORM_MANIFOLD` /
  `UNIFORM_COREWISE` and the `shared(...)` wrappers of all four -- `use_jit` included; per stack element the
  uniform exact model is the ragged one. It gives the superlinear Newton tail where Gauss-Newton is linear on
  a nonzero-residual fit (q-quadratic with `cg_forcing_power=1.0`; the default stays `0.5` in both modes),
  at about 3-4× the cost of a Gauss-Newton Hessian-apply (measured 2.8-3.9× on numpy CPU across the six kinds;
  the two-hole's memory peak is ~2× the Gauss-Newton transpose's). Per Newton step the model does one misfit
  transpose, shared by the gradient (an exact model's gradient is the Gauss-Newton one, bit for bit) and the
  curvature term. `curvature_damping` (default `None` = `backend.geometry.DEFAULT_CURVATURE_DAMPING = 1e-6`,
  relative to `‖X‖_HS`) damps the lift's pseudo-inverses; it raises with the Gauss-Newton model and on a
  corewise geometry, where nothing would read it. Where the representable set is flat (a slot at maximal
  rank; every slot at `d = 1`) the curvature term vanishes by itself, and the manifold `d = 1` model skips
  it. At a zero-padded continuation restart the clipped lift drops the new zero-singular-value directions
  from the curvature (no special case); on the shared manifold the lift is **tied** -- each sharing group's
  coordinates lift to ONE raw factor direction, `U̇_g = M_g^{+ε}[V_i₁; …]`, against the same stacked-`S` SVD
  the tied projection uses, its transpose summing the group's copies -- the normal part is taken against the
  shared misfit gradient, a padded restart's zero `s_g` levels filter to exactly 0, and the shared retraction
  is second order as measured (O(h²)), not proven. On the uniform layer every padded slot of a direction is
  masked (with the masks of the FRAME, a strict subset of the point's at TT slack) before the second
  derivative sees it -- the masks are load-bearing there, not hygiene -- and every output is re-masked; from a
  numerically full-rank start a uniform exact run is the ragged run (counts and objective row by row), from a
  zero-padded restart the two layers' frames legitimately differ and each converges on its own.
  `docs/fitting_and_optimization.md` §4.12.
- **Trust-region step control in `newton_cg`** (both layers): `step_control='line_search' | 'trust_region'`
  (`None`: the line search with Gauss-Newton, unchanged bit for bit; the trust region with the exact Hessian;
  either combines with either) and `tr_radius0`. Steihaug-Toint CG inside `‖p‖ ≤ Δ` -- it steps to the boundary
  on nonpositive curvature or when it would leave the region -- then one trial `retract(p)`, accepted iff
  `ρ = Δf / (gᵀp + ½pᵀHp) > 0.1`; `Δ ← ¼‖p‖` when `ρ < 0.25`, `Δ ← min(2Δ, 10⁴Δ0)` when `ρ > 0.75` on a
  boundary step; `Δ0 = tr_radius0`, by default the Gauss-Newton Cauchy length `‖g‖³/⟨g, H_GN g⟩`
  (`tr_radius0` with the line search raises, as does `on_line_search_failure='accept'` with the trust region).
  A rejected trial keeps `x` and its local model and counts toward `max_newton`. Two new `stop_reason` values,
  checked only after a rejection: **`'objective_floor'`** -- the predicted change is below the objective's
  floating-point resolution, `|pred| ≤ 10·ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|)` with `ε` the residual dtype's machine
  epsilon: the attainable accuracy is reached, **not a failure** -- and **`'trust_region_floor'`**
  (`Δ < 10⁻¹²·Δ0`). A trust-region `NewtonInfo` row has `ls_steps = ls_failed = None` and `alpha = 1.0`
  (filter history rows on `step_control`).
- **`NewtonInfo` fields**, all defaulting to `None` (so a hand-built row needs none) and carried in
  `stats['history']`: `g0_reference` (the Newton-stop reference: `'zero'` / `'warm_start'` / `'override'`),
  `cg_reference` (the CG-forcing one), `step_control`, `hessian`, `stop_reason` (on the last row), and the
  trust-region / exact ones `tr_radius`, `tr_accepted`, `cg_boundary`, `pKp` (the curvature term's part of
  `pHp`), `lift_sigma_min` (the smallest lift singular value; a shared group's `s_g` in place of its modes'
  own), `lift_eps` (the absolute lift damping). The display's `step` segment reads `TR Δ … ✓/✗` on a
  trust-region row, CG's symbol `∂` on a boundary stop, and an exact row appends `κ σ ε` (`κ = pKp/(pHp −
  pKp)`).
- **The frontend exact model**: `fitting.LocalModel` gains the `curvature` field (the backend
  `CurvatureState`, a jax leaf: a rebuilt model or a new damping does not recompile) and the derived read-only
  `is_exact`; new methods, in both modes, `hessian(p)` / `quadratic(p)` (the mode's Hessian action and form --
  `gn_hessian` / `gn_quadratic` on a Gauss-Newton model, plus the curvature term on an exact one) and
  `retract(p)` (`geometry.retract(p)` at the model's frame, with the shared manifold's stored companion -- the
  twin of `backend.optimizers.LocalModel.retract`); on an exact model only (a Gauss-Newton one raises),
  `curvature_hessian(p)` / `curvature_quadratic(p)`, the curvature term alone. `evaluate(p)` is mode-aware (the
  Gauss-Newton value is unchanged). The frontend run is the backend run, bit for bit; the exact `hessian(p)`
  sums its two gauged halves and so equals the backend `hvp` to rounding.
- **The exact mode's backend surface.** `backend.optimizers.LocalModel` gains `curvature`, `is_exact`,
  `curvature_hvp`, `quadratic` and `curvature_quadratic` (`gradient`, `gn_quadratic`, `jacobian` and `retract`
  are unchanged); `backend.optimizers.CurvatureState` (the model's one misfit gradient and the geometry's
  per-frame curvature data, pytree leaves). The geometries gain four exact-mode members --
  `curvature_precompute`, `lift`, `lift_transpose`, `tangential_curvature` -- with
  `backend.geometry.ManifoldCurvatureData` (diagnostics `sigma_min` / `eps`) and `DEFAULT_CURVATURE_DAMPING`;
  the kinds gain `corewise_hessian` (under Changed). The building blocks, each a standalone backend function
  (ragged ones polymorphic over uniform supercores; uniform `ut3_` / `utv_` / `ufv_` twins mask their inputs
  with the point's or frame's masks and re-mask their outputs):
  - **the lift** -- `backend.linalg.filtered_reciprocal` / `damped_pseudo_inverse` (the clipped, optionally
    Tikhonov-damped reciprocal of a spectrum, and the pseudo-inverse built on it);
    `backend.fv_operations.fv_center_factors` (a frame's centers `H_i`, Tucker factors `S_iᵀ` and bond factors
    `T_i`, recomputed by zipper), `LiftFactors` and `fv_lift_factors(frame, curvature_damping)`;
    `backend.sharing.fv_tied_lift_factors` (a shared point's tied lift factors; `LiftFactors` gains
    `shared_data` / `tied_filters`); `backend.tv_operations.tv_corewise_lift` / `tv_corewise_lift_transpose`,
    exact at zero damping on every numerically full-rank orthogonal frame, minimal or not; the uniform
    `ufv_operations.ufv_lift_factors` / `ufv_tied_lift_factors` and `utv_operations.utv_corewise_lift[_transpose]`
    (each block clipped at its REAL dimensions; padded singular values exactly 0);
  - **the T3-to-T3 term** -- `backend.t3_linalg.t3_inner_product_corewise_transpose` (the gradient of
    `θ ↦ ⟨z, Φ(θ)⟩`), `t3_precompute_inner_product_sweep` and `t3_inner_product_corewise_hessian[_from_sweep]`
    (its Hessian on a stack of directions, by a two-hole sweep), the tangent zippers
    `backend.tt_operations.tt_zipper_tangent_left_to_right` / `_right_to_left`, and the uniform
    `ut3_linalg.ut3_inner_product_corewise_transpose` / `ut3_precompute_inner_product_sweep` /
    `ut3_inner_product_corewise_hessian[_from_sweep]`;
  - **the sampling terms** -- per kind, the derivative of its corewise transpose along raw core directions by a
    hand-written two-hole sweep (exact, symmetric; the weight enters as `ω²r`, as in the gradient):
    `backend.sampling_derivatives.t3_probe_corewise_derivatives_hessian[_from_sweep]` (its assemblies W-chunked
    by `chunk_size` like the transpose's) with its public pieces `compute_deta_tilde_tangent_jets`,
    `compute_tau_tilde_tangent_jets` / `compute_sigma_tilde_tangent_jets` (the dotted adjoint sweeps),
    `compute_dxi_tilde_tangent_jets`, `assemble_tucker_tangent_variation_jets` and
    `assemble_tt_tangent_variation_jets` (factored by the product rule);
    `backend.probing.t3_probe_corewise_hessian[_from_sweep]` (with `compute_deta_tilde_tangent`,
    `compute_tau_tilde_tangent` / `compute_sigma_tilde_tangent`, `compute_dxi_tilde_tangent`,
    `assemble_tucker_tangent_variations`, `assemble_tt_tangent_variations`);
    `backend.apply.t3_apply_corewise_hessian[_from_sweep]` and
    `backend.entries.t3_entries_corewise_hessian[_from_sweep]` (the residual-seeded right context swept through
    the cores); `sampling_derivatives.t3_apply_corewise_derivatives_hessian[_from_sweep]` /
    `t3_entries_corewise_derivatives_hessian[_from_sweep]` (with `compute_sigma_hat_tangent_jets`, beside
    `compute_sigma_hat_jets`); and their uniform twins `backend.ut3_sampling.ut3_{probe,apply,entries}_corewise_hessian[_from_sweep]`,
    `ut3_probe_corewise_derivatives_hessian[_from_sweep]` and `ut3_{apply,entries}_corewise_derivatives_hessian[_from_sweep]`;
  - **chunk sizing** -- `estimate_chunk_size` / `max_chunk_size_within` take `hessian='gauss_newton'` (the
    default, the transpose-only answer) or `'exact'` (anything else raises `ValueError`); `'exact'` sizes the
    chunk so that the two-hole, whose chunk costs ~1.3-2.2× the transpose's per row, also fits.
    `chunk_size='auto'` resolves to `None` for the five kinds other than `probe_derivatives` in both modes, as
    their transposes do not chunk.
- **`g0_reference`** on `newton_cg` and `gradient_descent` (frontend and backend): `None` (the geometry's
  own), `'zero'` or `'warm_start'`, case-insensitive. An explicit `'zero'` on a geometry with no zero-point
  frame (a corewise one) is a `ValueError`; a vanishing zero reference (e.g. all-zero data) falls back to
  the warm start with a `RuntimeWarning` by default and raises when `'zero'` was asked for explicitly.
- **The canonical zero-point frame**: `backend.fv_operations.fv_zero_point_frame(frame, groups, seed)` and
  its uniform twin `backend.ufv_operations.ufv_zero_point_frame`, with the fixed seed
  `fv_operations.ZERO_FRAME_SEED = 0`. Seeded Haar Tucker factors (one per sharing group, from a stream
  keyed by the group's first mode) and identity-prefix TT cores: rank-independent, nested, and the same
  real blocks on both layers. A Haar completion because a coordinate-aligned one gives a reference of
  exactly 0 on data with no energy on its leading coordinates.
- **`Geometry.zero_point_frame(frame)`**, an **optional**, duck-typed member: the four backend geometries
  define it (`None` on the corewise ones). A custom geometry without it keeps working, with the warm-start
  reference as its default.
- **`optimizers.least_squares_problem(geometry, kind, sample, data, x0, order, weight, regularizer,
  chunk_size, batch, hessian)`**, the frontend twin of `backend.optimizers.least_squares_problem`: it builds the
  backend `Problem` from the frontend vocabulary (a geometry singleton or `SharedGeometry`, a kind name,
  `order` / `weight`, a ragged or uniform `x0`) -- the constructor the four optimizers use, now public
  for scripts that build local models or drive a backend optimizer directly. `hessian` (`'gauss_newton'`
  default, or `'exact'`) is the mode the problem will be solved in: it does not fix the mode, it sizes
  `chunk_size='auto'` for the exact Hessian's two-hole too (`newton_cg` passes its own). It returns
  **`optimizers.LeastSquaresSetup`**, a frozen dataclass with `.problem`, `.x0_cores` (the backend
  starting cores, reduced to minimal ranks where the optimizers reduce them) and `.rewrap` (backend cores
  -> the frontend tensor). Module-level only, not re-exported at the root.
- **`backend.geometry.UniformManifoldGeometryOps.from_frame(frame_data, plain_masks, sharing)`**: the uniform
  manifold geometry from a frame already in hand -- its variation masks are the frame's own, gauge-shifted --
  the same geometry as `from_point` without re-orthogonalizing. The uniform `fitting.LocalModel` builds its
  backend geometry this way (one orthogonalization fewer per regularized or exact model).

## [2026.2.0] — 2026-08-25

### Changed — breaking

- **The optimization layer's axis objects are classes, not records of closures.** A geometry and a
  sampling kind are now frozen dataclasses whose *parameters are fields*; their behaviour is methods.
  This is what makes them compare and hash **by value**, which matters because both ride as jax
  `aux_data` and therefore form part of the compilation cache key. Rationale, measurements and the
  rejected alternatives: [`contributor/parameters_not_closures.md`](contributor/parameters_not_closures.md).
  - **New `backend/geometry.py`** with `ManifoldGeometryOps` / `CorewiseGeometryOps` and their
    `Uniform*` twins (the uniform ones carry the fixed rank they were built at; use `from_point`).
    Removed: `backend.optimizers.GeometryOps`, `MANIFOLD_OPS`, `COREWISE_OPS`, `shared_geometry_ops`,
    and `backend.uniform_fitting.uniform_{manifold,corewise,geometry}_ops`.
  - **Sharing is a `groups` field**, not a wrapper — one class and one code path for shared and
    unshared. The frontend `shared_manifold` / `shared_corewise` constructors are unchanged.
  - **`SamplingKind` is a class hierarchy** (`ApplyKind`, `EntriesKind`, `ProbeKind`, the three
    `*DerivativesKind`, and their `Uniform*` twins). The `*_kind` constructor spellings still work.
    Removed: the `identity` field and its `__eq__`/`__hash__`, and the six uniform builder functions
    `uniform_{apply,entries,probe}_kind` / `uniform_{apply,entries,probe}_derivatives_kind` (use
    `Uniform*Kind.from_point(x0_data, **parameters)`, or the unchanged `uniform_sampling_kind` /
    `uniform_derivatives_kind` dispatchers). A custom kind is now a **subclass**; deriving one with
    `dataclasses.replace` no longer type-checks, and that is the point — see below. `ScalarOutputKind`
    and `ProbeOutputKind` are public, so a new operator can inherit the `‖·‖²` reductions.
  - **`fitting.UniformGaussNewtonModel` is removed.** One `GaussNewtonModel` serves both
    representations; the factories still dispatch on `x`. It is deliberately not aliased.
  - `optimizer_display` gates its error table on `kind.has_block_sumsq` rather than on a `block_sumsq`
    field being `None`. `block_sumsq` is optional; the flag is declared by whoever implements it.
  - **A custom backend geometry needs three more members**: `stack_shape(x_cores)`, `base_point(frame)`,
    and a `precompute` that is a *callable* returning `None` rather than `None` itself. The `Geometry`
    protocol in `backend/optimizers.py` lists the full surface.

- **Optimizing a STACKED point raises `NotImplementedError`.** It never worked -- `newton_cg` and
  `gradient_descent` failed on `float()` of a shape-`C` objective, `mc_sgd` on a broadcast, and `adam`
  once its loss logging first fired -- but it failed obscurely, from deep inside the loop. Building the
  local model on a stacked point *is* supported and still works, so rolling your own loop over a stacked
  problem is the route. Stacked optimization is possible future work.

### Fixed

_The items below came out of the 2026-08-22 whole-library review (`dev/review_2026-08-22/`)._

- **The safe-mode trace detector is the committed-array probe alone** (review H6-12). The old primary
  detector, `jax.core.trace_state_clean`, does not exist in jax 0.10 -- every check on jax inputs paid a
  raise/catch before falling back -- and its docstring promised any-transform detection the probe never
  delivered. Behavior under jit is unchanged (checks skip); under `grad`/`vmap` with concrete operands
  the checks run, as they always effectively did -- harmless and now documented. The batching docs also
  record why a stacked `UniformTuckerTensorTrain` cannot be `vmap`-ed at all (masks are static aux; use
  the native `C` stack).

- **The uniform same-frame guard compares real (masked) content only** (review H5-5). Two frames
  identical up to the don't-care padding now count as the SAME frame -- the tangent space depends only
  on the real content -- so `UT3Tangent` arithmetic / `stack_tangents` between a frame and a re-padded
  copy of it works instead of raising "different tangent spaces". `safety.frames_equal` itself stays
  representation-agnostic; its contract is now explicit: callers pass real content, and the uniform
  call sites mask their supercores first. (This also makes `UT3Frame`'s documented "frames_equal on
  the masked supercores" true.)

- **The review's oracle sweeps are permanent tests** (Phase D): `tests/test_oracle_sweep.py` runs the
  O1 sampling/tangent sweep (dense einsum + exact combinatorial jet oracles + adjoint identities,
  ragged and uniform incl. varying-rank stacks) and the O2 fitting sweep (polynomial-interpolation
  oracle vs `GaussNewtonModel`; optimizer trajectories vs hand recomputation, ragged == uniform) from
  verbatim copies of the review scripts in `tests/oracle_sweeps/`. Two tiers: always-on (full O1 + full
  O2 models + a pairwise-covering optimizer subset) and `T3TOOLBOX_SLOW_TESTS=1` for the full optimizer
  matrix -- a required release-gate step, so nothing the review matrix covered stops being enforced.

- **Small ergonomics from the review's E list** (R9-10, R7-11, R3-7): ``chunk_size`` now threads
  through both frontends' ``probe_corewise_derivatives_transpose`` (and the uniform backend wrapper) --
  it existed only on the ragged backend and the tangent-level transposes; ``chunk_size='auto'``
  resolution reads supercore shapes without pulling the arrays to host, and the fallback chunk size is
  the single ``backend.sampling_derivatives.DEFAULT_CHUNK_SIZE`` constant; the minimal-rank recurrence
  in ``backend.ranks`` uses the dispatched backend throughout (three stray ``np.minimum`` calls made it
  jit-hostile).

- **jit cache-key hygiene on the value-hashed aux family** (reviews H1-5, H1-6, R2-7, H2-8, R7-13).
  The mask holders' `hash` and `==` now derive from one content key (they could disagree on dtype and
  silently zip-truncate on length); a jax-array field in a `ValueHashedFields` aux raises a directive
  TypeError (device arrays belong in leaves); the aux objects (mask holders, uniform geometries and
  kinds) store defensive **read-only copies** of their mask arrays, so mutating a caller's mask in
  place can no longer stale a cached cache key -- in-place writes to stored masks now raise;
  `shared(...)` geometries key their identity (and jit aux) on the **canonical partition**, so label
  spellings of the same partition share one compiled program, and a `SharedGeometry` subclass now
  survives the jit round-trip as itself. The `stack(unstack(x))`-under-jit findings were verified
  already fixed by the review's static-axes `moveaxis` and are pinned by a regression test.

- **Obscure errors on malformed inputs became structural guards** (the review's E-cluster sweep,
  2026-08-24: R2-8, R2-12, R2-13, R3-6, H3-7, R8-6, R8-9, R1-15, R10-6, H3-8, R9-9). Str leaves no
  longer recurse the tree helpers forever; `tree_zip` rejects structure mismatches instead of
  silently truncating; `truncated_svd(min_rank > max_rank)` raises (min used to silently win);
  `t3_inner_product` takes list/tuple mixes and `t3_sum_stack` an ndarray axis; uniform `*` is
  scalar-only with a clear TypeError, uniform `stack` validates the static layout, and uniform
  `minimal_ranks` stays host numpy on jax-backed trains; the ragged tensor-weight ops check
  rank/stack consistency (one-metric broadcast still allowed); `COREWISE.retract` rejects a
  detectable manifold-frame tangent; `SharedGeometry` names a wrong-layer point/frame. One
  regression test per finding.

- **The uniform frame at a numerically rank-deficient point loses no tangent directions** (review
  S1b -- the last open review item). Every kept-basis SVD in the uniform orthogonalization and
  T3-SVD sweeps now goes through the new mask-aware `backend.linalg.pad_safe_svd`, so the
  `sigma ~= 0` completion columns stay OFF the padding instead of landing in padded slots that the
  masks then erase. Before the fix, a zero-padded `resize` warm start -- the rank-continuation
  restart -- produced a uniform frame whose masked real block was genuinely rank-deficient (60/60
  trials), silently losing exactly the tangent directions continuation needs to grow into. Affects
  `UT3Frame.from_ut3` / `ut3_orthogonal_representations`, the per-core `ut3_*_orthogonalize_*` ops,
  and `ut3svd` / `ut3_rank_adjustment_sweep` / `ut3svd_orthogonal_representations` (unshared and
  SF-T3 shared). Regression tests: `TestPadSafeFrame` in `tests/test_uniform_frame_variations_format.py`.

- **Uniform `+`, `-`, `squash_tails` and `sum_stack` read padding garbage.** `ut3_squash_tails` summed
  the leading/trailing TT bond over *every* slot, including the padded ones the equivalence contract
  declares don't-care -- and a corewise gradient step (`adam(UNIFORM_COREWISE, …)`, `UNIFORM_COREWISE.retract`)
  leaves exactly those slots nonzero, so `x_fit + y` was silently wrong while `to_dense`/`norm` (which mask
  on entry) were right. It now masks on entry.
- **`t3m` with boundary TT ranks `r0, rd != 1`.** `inplace_fused` (the default) never SVD'd the last bond,
  so an unsquashed trailing bond survived as `rd_x · rd_y` and escaped `max_tt_ranks`; `swap` contracted the
  two operands' trailing bonds against each other (silently wrong when equal, a raw einsum error when not)
  and ignored a per-position `max_tt_ranks` given as a numpy array. Every `t3m` method now canonicalizes
  both operands' boundary bonds to 1 on entry -- the rule, and why the exact `*`/`t3_mult` deliberately do
  not, is in [`t3m_methods.md`](t3m_methods.md).
- **`entries_ambient_transpose` returned zero factors for a negative index.** Its one-hots were built with
  `arange(N) == index`, which matches nothing for `-1`; the forward `entries` and the tangent/corewise
  transposes wrap numpy-style, so the adjoint identity silently failed. All four now agree (`eye(N)[index]`).
  Documented alongside: an out-of-range index raises under numpy but clamps under jax (gather semantics).
- **The documented singular-value-metric recipe applied the σ's in the wrong gauge.** `docs/weighting.md`
  paired `T3FrameWeights.from_t3weights(T3Weights.from_t3svd(x))` with a frame from
  `t3_orthogonal_representations(x)`, which re-SVDs the already-orthonormal Tucker factors of a T3-SVD
  result -- a degenerate spectrum, so the frame's Tucker basis comes back rotated by an arbitrary orthogonal
  matrix relative to the singular basis, and per-coordinate σ-weights then weight the wrong directions
  (unstacked too; the planning measurement said "stacked only"). New **`t3svd_orthogonal_representations(x, **t3svd_kwargs)`**
  (+ the `ut3svd_` twin, both exported at the root) returns `(frame, variations, T3Weights)` from ONE SVD
  with the frame built `already_left_orthogonal=True`, so its Tucker basis is the singular basis; the recipe
  and the `from_t3svd` docstring now say so.
- **The shared-factor companion was wrong on a frame converted between layers.** `fv_shared_frame_data`
  recomputed the centers by re-running the SVD sweep that built the frame, which reproduces the
  construction's sign choices only when it is the same SVD on the same arrays; on a `UT3Frame.to_t3frame()`
  leaf -- the route `UniformManifoldGeometry.project_ambient` recommends for dense gradients -- the tied
  projection was silently 30% off (the group spectrum, being gauge-invariant, looked right). The centers
  are now the zipper of the stored chains (`H_i = L_i Z_{i+1}`, no SVD), exact and gauge-consistent for a
  frame built by either layer; the uniform twin masks first, and the "frames packed from ragged are not
  guaranteed" caveat is gone.
- **`jax.grad` through uniform `norm()` / `inner()` / `ut3_weighted_norm` / `ut3_weighted_inner` was all-NaN on
  any train with rank slack** -- the default orthogonalized path differentiated through the SVD, whose JVP
  has `1/(σᵢ²−σⱼ²)` terms and a padded train has several exactly-zero σ's. New backend twins
  `ut3_norm` / `ut3_inner` (closing a ledger item) keep the precise orthogonalized VALUE and carry a
  `custom_jvp` with the exact multilinear derivative (`2⟨T, dT⟩`, via the zipper with the orthogonalized
  side held fixed -- no SVD in the derivative path); the frontend and the weighted ops route through them.
- **`backend.optimizers.Problem.objective(x, data=…)` / `.local_model(x, data=…)` ignored `data`** when
  `sample` was omitted, silently scoring the training data; `sample=` alone crashed with a bare `TypeError`.
  The pair now goes together or not at all (a structural error otherwise).
- **The regularized objective was wrong at a raw point on the ragged manifold.** `ManifoldGeometryOps.point_norm_sq`
  read `‖last TT core‖²`, exact only for a left-orthogonal point (measured 3 where the truth was 1400 on a
  `randn` point). Backend-only: the optimizers evaluate the regularizer through the frame or at retraction
  outputs, so no optimizer result or `stats` row was affected. It now left-orthogonalizes first (no `W`
  factor, negligible beside the misfit it sits next to), matching the uniform twin.
- **`UT3Variations.sum_stack(axis=-1)` / `UT3Tangent.sum_tangents(axis=-1)` summed over the MODE axis** (the
  raw `1 + axis` sent `-1` to array axis 0), silently when `K == d` and with an obscure shape error
  otherwise. Negative axes now count from the last stack axis, as in numpy and the ragged twin; out of
  range raises.
- **A structural tangent mismatch was caught only by the numerical same-frame guard**, which is skipped
  under `safety.unsafe()` / a jax trace -- so `a + b` for tangents at frames of different rank structure
  broadcast silently there. The core-shape comparison now runs unconditionally (structural problems always
  error), in `T3Tangent` and the fitting model's trial-tangent guard.
- **30 structural checks were written as `assert`** (`x * ndarray` shape, stack-axis ranges, core-tuple
  lengths, `corewise` operand types, `dense_probe` vector shapes, …): a bare `AssertionError` normally, and
  no check at all under `python -O`, where a wrong-shaped `x * ndarray` broadcast silently. All are
  `ValueError` / `TypeError` with a message now.
- **The gauge precondition compared an absolute residual against the relative tolerance.** `gauge_residual`
  was `max|UᵀV|`, which scales with the tangent, while `MANIFOLD.inner`/`norm` threshold it at
  `rtol` (1e-9 numpy, 1e-5 jax): a correctly gauged tangent of norm ≳1e8 failed in numpy, and on jax's
  default float32 one of norm ≳50 -- the documented jax-eager safe-mode use -- while a tiny ungauged
  tangent passed. The residual is now relative (each gram divided by its variation core's norm, per stack
  element), on both layers.
- **The tangent/corewise `apply`/`entries` transposes rejected a bare Python float residual** (the natural
  unstacked case; the ambient twin's own doctest passes `1.7`).

- **`d = 1` on the ragged manifold:** `MANIFOLD.project_ambient(frame, <T3>)`, `project_ambient(…, method='t3svd')`
  and `MANIFOLD.transport` raised an `IndexError` (an empty TT chain has no zipper); `dense_probe` raised on a
  one-mode tensor with a probe stack. A one-mode T3 is a vector; these now degenerate to that case like
  everything else.
- **`UNIFORM_MANIFOLD.transport` / `project_ambient` crashed on a `K`-stacked tangent or gradient** (the
  frame's `C`-stack gauge masks were handed to `K+C` variations and failed in a reshape); the ragged twins
  accepted `K`. The masks are now broadcast over `K` (new `ufv_masking.ufv_variation_masks_over_stack`, the
  same rule the sampling transposes already used).
- **`stack()` was not jittable** (`TuckerTensorTrain.stack`, `T3Frame.stack`, `T3Tangent.stack_tangents`, the
  uniform twins): `moveaxis` was given an `arange` source, which is a tracer under `jit`.
- **`adam` on a ragged manifold with a non-minimal-rank `x0` crashed at step 2** (its moment trees were
  allocated at `x0`'s core shapes; the first retraction drops the redundant rank). A ragged manifold `x0` is now
  reduced to minimal ranks on entry, mirroring the uniform path's `uniform_minimal`; a minimal start is untouched.
- **A slack-padded `x0` crashed every uniform manifold optimizer at step 2.** `UniformTuckerTensorTrain.from_t3(x, n=, r=)`
  (the documented "force a larger pad") passes the minimal-rank gate, but `utv_retract` returned its point at
  the max rank `ut3svd` kept rather than at the frame's padded dims (its docstring promised the latter), so
  the loop-invariant masks no longer fit. The retraction now re-pads (new `backend.ut3_operations.ut3_pad_ranks`).
- **`newton_cg(verbose=True, val_data=…)` without `val_sample` failed deep inside the kind**, and `val_sample`
  alone was silently ignored; both now raise at the entry (`make_newton_display` too).
- **`uniform_least_squares_problem`** accepted any non-`'manifold'` geometry string as corewise (so `'Manifold'`
  silently fit on the wrong geometry), and built a `Problem` for a derivative kind without `order=` that failed
  on first use. Geometry and kind strings are validated (case-insensitively, see below) and `order` is required up front.

- **Structural validation gaps and wrong messages** (each a deep or misleading failure before):
  `check_fv_pair` accepted a frame and variations with different numbers of cores (four ops then returned
  partial sums); `T3Frame.validate`'s Tucker-rank message printed stack dimensions on a stacked frame;
  `entries()` with a wrong-length *list* index raised `AttributeError` instead of the documented
  `ValueError`; `share(rtol=…)` on a stacked T3 failed inside `truncated_svd`; uniform `+` / `inner` on
  operands with different padded widths `N` raised raw numpy errors; the six `GaussNewtonModel` factories
  did no validation of the sample / residual against the point; `set_default_safety(None, None)` was
  accepted and then every check crashed (it now means *unsafe by default*, the one script-level way to
  get it; a lone `None` is rejected); `has_numerically_minimal_ranks()` raised on a stacked train (now a
  per-element bool array like the other checkers).

### Changed

- **`==` and `hash` are now explicit-only on every runtime array-carrying class** (review R1-13
  extended; ruled 2026-08-24). `TuckerTensorTrain`, `T3Weights`, `T3Frame`, `T3Variations`,
  `T3FrameWeights`, `T3Tangent` and their six uniform twins refuse `==` with a TypeError naming the
  named checks (`x == x` stays True via the identity fast path) and are **unhashable** -- the
  equality of a floating-point tensor representation is not a well-posed operator question, so the
  user says which equality they mean: `a.allclose(b[, rtol=, atol=])` for what the objects
  REPRESENT (numerical, per stack element; gauge/padding-invariant for trains; the BASE POINT for
  frames, with `safety.frames_equal` answering the same-FRAME question), `a.corewise_equal(b)` for
  the bitwise representation, `a is b` for identity. Previously `==` raised numpy's ambiguous-truth
  error (`T3Frame`: silently compared identity -- a vestige of the pre-safety-redesign aux_data era,
  per its own history). Value-based hash/eq remains exactly where jit needs it: the aux_data family
  (mask holders, geometries, kinds). Rule + rationale: `backend.common.ExplicitEquality`. The
  pre-existing `allclose` methods (`T3Tangent` / `UT3Tangent` / `UT3Frame`) are unified into the
  family: default `rtol` is now the ambient safety default (same value on numpy float64), the
  reference is the symmetric `max(||a||, ||b||)` (was `||other||`), and the tangent twins now CHECK
  the same-frame precondition they used to assume.

- **Citing T3Toolbox means citing the software, not the T4S paper.** `CITATION.cff`'s
  `preferred-citation` used to redirect citations to the research preprint the library grew out of;
  the library is a general-purpose T3 toolkit and is cited as software. The paper moved to the CFF
  `references` list (cite it when building on its research contributions); README / docs wording
  aligned.

- **The six `utv_*_transpose_from_sweep` hooks now default `sum_over_probes=False`, matching their
  ragged twins** (review H2-4). Each says it "shares" the ragged function, but the uniform defaults
  summed the probe stack `W` while ragged kept it -- so a raw-`.data` user porting ragged split-seam
  code to uniform silently got a different result shape. No shipped path changes (both frontends
  already defaulted `False`; the fitting kinds pass `True` explicitly). Breaking only for raw-backend
  callers that relied on the old uniform default: pass `sum_over_probes=True` explicitly.

- **A failed Armijo line search stops `newton_cg` / `gradient_descent` instead of silently accepting
  an ascent** (review R7-7). Exhausting every halving (40 / 50) used to accept the last trial anyway --
  measured objective *increases* accepted at the precision floor, ~2×40 objective evaluations per
  stagnant iteration -- and the recorded `alpha` was one halving past the step actually taken, so that
  row's `delta_f` / `rho` / `step_rel` described a step never tried. Now: the default
  `on_line_search_failure='stop'` rejects the step and terminates; `'accept'` opts into the old
  take-the-step behavior as a deliberate escape mode (it can bump a stagnant iterate loose);
  `NewtonInfo` / `stats['history']` gain `ls_failed`, `gradient_descent`'s stats gain
  `'line_search_failed'`, and `alpha` now records the last trial actually evaluated.

- **The ragged backend geometries' `inner` / `point_norm_sq` are per-element over the frame stack,
  matching the uniform twins and the frontend** (review H3-5). `ManifoldGeometryOps.inner`,
  `CorewiseGeometryOps.inner` / `point_norm_sq`, and `t3_left_orthogonal_norm_sq` used to collapse the
  stack `C` to a scalar while `UniformManifoldGeometryOps.inner` and `MANIFOLD.inner` returned shape
  `C` -- a silent cross-layer asymmetry for a raw-`.data` user composing a stacked loop. Unstacked
  behavior is unchanged (a 0-d scalar); shipped optimizer paths reject stacked points up front and are
  unaffected.

- **The uniform manifold frame is gauge-equivalent to ragged, no longer bit-identical.** The old
  bit-equality was an accident of both layers feeding the same matrices to the same LAPACK kernel;
  the pad-safe sweep (previous section) computes the same subspaces and singular values through a
  different -- still fully deterministic -- factorization route, so gauge-carrying cores agree with
  ragged only up to the SVD's inherent gauge freedom (column signs, rotations within equal-`sigma`
  clusters, the choice of null-space completion). Every gauge-invariant quantity -- objectives,
  gradient norms, optimizer trajectories, represented tensors -- still matches ragged exactly.
  The contract statement for gauge-carrying operations is now in `docs/uniform_equivalence_contract.md`.

- **jax requested but not installed: run on numpy and warn, never raise.** `TuckerTensorTrain.randn(use_jax=True)`
  / `UniformTuckerTensorTrain.randn(use_jax=True)` used to die with a bare `NameError`, `to_jax()` /
  `load(use_jax=True)` silently returned numpy, and the optimizers' `use_jit=True` raised. The policy is now one
  rule (`backend.common.jax_or_warn`): the request runs on numpy with a one-time `RuntimeWarning` naming the
  `t3toolbox[jax]` extra -- a project developed without jax on one machine and deployed with it on another runs
  unchanged on both. (`use_jit=True` with jax *present* still auto-converts to jax, as in 2026.1.0.)
- **Geometry and kind strings are case-insensitive** on the frontend optimizers and `uniform_least_squares_problem`
  (`'Manifold'`, `'PROBE_DERIVATIVES'`, …).
- **`adam` on a manifold geometry warns**: its per-coordinate moments live in the gauge-dependent core
  coordinates, so its iterates depend on the backend / representation (measured ~1e-2); `COREWISE` is the
  intended geometry, `mc_sgd` / `newton_cg` the gauge-invariant manifold optimizers.
- **A per-mode residual weight may have more rows than modes.** The extra rows are ignored (intended: one
  weight rides through a continuation scheme that adds modes), now on both layers -- the frontend used to
  reject it while the backend truncated silently. Fewer rows than modes is a structural error on both.

### Fixed (continued)

- **`d = 1` on the uniform layer.** The uniform boundary-bond squash duplicated the single core, which took
  down every squashing op (`+`, `-`, `norm`, `inner`, `t3svd`, `rank_adjustment_sweep`, `UT3Frame.from_ut3`,
  `is_left_orthogonal`). A one-mode T3 now degenerates to the vector case on both layers, as intended.
- **A regularized fit of a stacked point silently mis-weighted, and now raises.** The data misfit keeps
  the frame stack `C` (one value per element) while every regularizer scalar collapses it, so
  `objective = misfit + ρ` added the whole-stack regularization total to *each* element -- inflating the
  effective `λ` by about `|C|`, unevenly. The regularizer *gradient* was per-element correct, which is
  what made it easy to miss. No test combined `stack_shape` with a regularizer.

- **A derived sampling kind silently reused its parent's compiled program.** `dataclasses.replace`
  copied the hand-maintained `identity` tuple unchanged, so `dc.replace(APPLY, forward=<other math>)`
  compared equal to `APPLY`; under `jit` it returned `APPLY`'s answer (measured: 115.302888 where eager
  gave 28.825722). Unrepresentable now — a variant is a subclass, hence a distinct type.

### Documentation

- **`rank_adjustment_sweep`'s orthogonality is conditional**, and the docs said so unconditionally: the
  sweep re-SVDs the TT cores and bonds and *preserves* Tucker orthonormality but never creates it, so its
  result is right-/left-orthogonal in the full sense only when the input's Tucker cores were already
  orthonormal (any `t3svd` result) -- the documented precondition, now stated at every site. The one real
  gap behind "compose both directions for guaranteed minimal ranks" -- a Tucker rank above its mode size
  (`n_i > N_i`), which no TT-side step can reduce -- is closed by a Tucker up-SVD at the start of the sweep.

- A sweep of doc ↔ code mismatches found by the 2026-08-22 review: the README / user-guide core diagram
  and frame-core listings (`d` cores, not `d+1`; `up_tucker_cores`), the Tucker-rank tuple, the uniform
  mask form (canonical prefix vs gappy working form), the registered-pytree list (the uniform classes were
  missing), the paper section cited for probing, stale "slice"/"deferred" module docstrings on the uniform
  layer, the `UT3FrameMasks` value-hash comment, `chunking.md`'s `'auto'` default (it is the frontend's),
  `sharing.md`'s "closure state", six `dev/regularization_design.md` paths (now in `dev/archive/`), the
  `t3m_methods.md` boundary-bond sentence, the `weighting.md` recipes and "same operations" claim, the
  `GeometryOps` name in the project guide, `backend.geometry` and `corewise` in the API reference, and the
  `save`/`load` doctests, which now write into a temporary directory instead of the working directory;
  and, found by the same review: `truncated_svd`'s documented truncation rule (it is the tail-Frobenius
  TT-SVD rule, not a per-singular-value cut), the `Geometry` protocol's member list, the `shared(…).frame`
  contract row and the rank-deficient-frame retraction caveat in `numerical_contracts.md`, the corewise
  transpose's description in `transposes.md` (a pullback, not a projection), the λ-vs-`draw` scaling
  note, the chunking memory caveats (two-chunk and kept-path regimes), the `resize` call in the uniform
  continuation loop, the retired identity-guard wording on `T3Tangent`, and `t3_norm(use_orthogonalization=False)`,
  which orthogonalized anyway (it now honors the flag; stack-shape mismatches in `+`/`inner` are
  `ValueError`s, as documented).

### Performance

- **The inner CG compiles once per fitting run instead of once per Newton iteration** (measured
  1 → 0 compiles per iteration on the uniform `probe_derivatives` path, warm). `_cg_solve(local_model, rhs, tol, maxiter, use_jit)` dispatches
  to one function compiled over `(local_model, rhs, tol, maxiter)`, so the cache key is the model's pytree
  treedef — value-based, thanks to the change above.
- **`mc_sgd` / `adam` per-step kernels compile once per shape signature**, process-wide, rather than
  once per optimizer call: the kernels are module-level functions and the jit wrapper is memoized on
  them, replacing a per-call closure that discarded its own cache.
- A user-defined kind or geometry now gets this for free, provided its parameters are dataclass fields.

## [2026.1.0] — 2026-08-20

### Added

- **The explicit equality checks**: `allclose(other, rtol=, atol=)` and `corewise_equal(other)` on
  all twelve runtime classes (see the `==` entry under Changed), `corewise.corewise_equal` (the
  bitwise tree comparison underneath), and `safety.comparison_rtol` (the ambient jax-aware default
  tolerance for pure comparisons; mode-agnostic, like `frames_equal`). Train `allclose` compares the
  represented TENSORS by `norm(a - b)` -- the difference train through the orthogonalized norm,
  numerically stable exactly in the `a ~= b` optimization-residual case.

- **Scalar-left multiplication and scalar division on the point/tangent classes** (review R1-12 /
  H4-8): `TuckerTensorTrain` gains `__rmul__` (`2.0 * x` used to raise while `x * 2.0` worked), and
  `TuckerTensorTrain` / `UniformTuckerTensorTrain` / `T3Tangent` all gain scalar-only `__truediv__`
  (`x / 2`). The ragged weighted frontends `t3_weighted_norm` / `t3_weighted_inner` gain the
  `use_orthogonalization` kwarg their backend and uniform twins always had (review H2-6), and
  `check_fw_pair` is exported as the docs already said (review R10-7). Per-axis uniform
  `sum_stack(axis=)` is deferred-and-documented (review H2-7; `contributor/deferred_and_rejected.md`).

- **`backend.linalg.pad_safe_svd`** -- the mask-aware SVD of a zero-padded matrix: the first
  `min(n, m)` triplets are exactly the economy SVD of the unpadded real block, **bitwise** zero on
  the padding, with no rank tolerance anywhere and one jit compile across mask patterns (masks are
  runtime data). Batched, backend-agnostic, symmetric in `(n, m)` (wide real blocks need no
  caller-side transpose), deterministic (fixed Haar sketch per width). The algorithm is Method D
  ("sketch-project") of the pad-safe SVD design packet, `dev/review_2026-08-22/repros/S1b/packet/`:
  pads are permuted to the trailing QR pivots (Householder reflectors then never touch a padded
  row), one small augmented SVD pins the surplus, and the right factor is rebuilt from
  `A^T U = V diag(ss)`. The uniform sweeps use it wherever an SVD produces kept basis columns.
  The complete derivation note -- problem, contract, algorithm, measurements, and the
  alternatives considered -- is `docs/pad_safe_svd.tex` (+pdf).

- **Shared Tucker factors (SF-T3)** — optimize over Tucker tensor trains whose Tucker factors are
  constrained equal within user-specified groups of modes (the SF-ETT decomposition of Molozhavenko &
  Rakhuba (2026), generalized from one trailing block to an arbitrary partition; the partition is
  always user-provided). A `sharing` spec is one hashable group label per mode, e.g. `(0, 0, 1)`;
  a shared T3 is an ordinary `TuckerTensorTrain` whose group factors are equal (redundant storage —
  a compute-not-memory feature). Ragged layer and its full uniform mirror:
  - **The shared geometries** — `shared(MANIFOLD, sharing)` with shorthands `shared_manifold(sharing)`
    / `shared_corewise(sharing)`, exported from the package root: drop-in geometry wrappers for every
    optimizer and fitting model. Projections post-pass onto the tied tangent subspace *in the base
    geometry's own metric* (manifold: the tilted least-squares projection through a per-frame SVD
    companion; corewise: the per-group mean), and the manifold retraction goes through a tied
    doubled-rank embedding plus the grouped `t3svd`, so every iterate stays exactly tied (one array
    per group).
  - **Grouped `t3svd(sharing=)` / `rank_adjustment_sweep(..., sharing=)`** — the paper-faithful
    two-phase truncation (TT rounding, then simultaneous group Tucker SVDs on concatenated
    matricizations), reporting one spectrum `s_g` per group; `sharing=None` or an all-singleton
    partition is the existing sweep exactly.
  - **`TuckerTensorTrain.share(sharing, ...)`** — the quasi-optimal shared initializer (exact
    common-span rewrite + grouped truncation), and the checker method
    **`has_shared_tucker_factors(sharing, rtol=)`** (per-stack-element bool).
  - **Shared rank bookkeeping** — `get_minimal_ranks(..., sharing=)` /
    `backend.ranks.compute_minimal_ranks(sharing=)` with the group ceiling
    `n_g <= min(N_g, sum_i min(N_g, rL_i*rR_i))` (per-mode ceilings ADD across a group, so a shared
    rank may exceed an individual mode's `rL_i*rR_i` — the unshared reduction would clip it and untie
    the group), `manifold.manifold_dim(s, sharing=)` (one Stiefel term per group; validated against
    dense tied-tangent ranks), and `frame_has_minimal_ranks(..., sharing=)`.
  - **Shared rank continuation** — `continuation_ranks(sharing=)` /
    `backend.ranks.compute_continuation_ranks(sharing=)`: a group's Tucker edges are ONE edge — one
    `κ_g = s_g[0]/s_g[-1]` in the conditioning pool, one growth decision applied group-wide, one
    `max_grow` candidate — with the shared useless-rank removal (`κ_g` is never worse than the group's
    worst per-mode condition number, and can be far better on complementary spectra). Plus
    `resize(..., sharing=)` for the zero-padded warm start: the group factor is padded once (one array
    per group), the represented tensor unchanged. A freshly padded restart carries exactly-zero new
    spectrum levels (the tied Tucker channel is gated); the escape runs through the untied TT-variation
    channel within the first Newton steps — which is why full shared rank is a diagnostic, never an
    enforced precondition.
  - **Uniform mirror, grouped truncation family** — `UniformTuckerTensorTrain.t3svd(sharing=)` /
    `rank_adjustment_sweep(..., sharing=)` / `has_shared_tucker_factors(sharing, rtol=)`, backend
    `ut3svd(sharing=)` (the two-phase grouped sweep in scan/supercore form: TT-bond rounding scan with
    the Tucker steps skipped, centers collected by the polymorphic right sweep, per-group SVDs on
    statically-gathered concatenations — mask-only truncation, ONE group rank mask at every group
    mode), `ut3_rank_adjustment_sweep(sharing=)`, the grouped host recurrence
    `compute_raw_sweep_ranks(sharing=)` (verified == the ragged grouped output ranks over randomized
    structures/caps), the masked checkers `ut3_sharing_residual` / `ut3_tucker_factors_shared`, and a
    sharing-aware `uniform_minimal` — required: the per-mode reduction silently unties a shared
    uniform start (it can clip a group rank to unequal per-mode values). All verified under the
    uniform equivalence contract (== the ragged grouped ops on real parts, per stack element,
    varying-rank stacks included), with exact output-mask assertions, garbage robustness, and
    jit-clean dispatch.
  - **Uniform mirror, tied tangent machinery** — the uniform companion `ufv_shared_frame_data`
    (the identical polymorphic derivation on the frame's stored supercores — deliberately NOT
    re-masked: the companion's exactness rests on reproducing the construction's own sweep on the
    same arrays, and the padded rows of each `S_i^T` vanish because completion rows are orthogonal
    to the centers' row space), the tied post-passes `ufv_share_tucker_variations` /
    `ufv_share_tucker_variations_corewise` (mask-and-delegate to the polymorphic ragged solves), and
    `shared_data=` threading through `utv_orthogonal_gauge_projection` / `utv_to_ut3` (the TIED
    doubled-rank embedding: `Udot` at every group mode, the companion's centers replacing the down
    cores, the variation block rebuilt at the up width) / `utv_retract` (tied embedding + the grouped
    `ut3svd`). Verified gauge-invariantly against the ragged twins (dense tangents/points at
    machine precision; outputs exactly tied).
  - **Uniform mirror, shared geometries + fitting** — `shared(UNIFORM_MANIFOLD, sharing)` /
    `shared(UNIFORM_COREWISE, sharing)`: the `SharedGeometry` wrapper now takes the uniform
    singletons too (uniform points/frames/tangents in and out; same value-hashed identity), the
    backend factories take `sharing=` (`uniform_geometry_ops` and both singles — the closures
    capture the partition beside the masks and populate `precompute` with the uniform companion),
    `uniform_least_squares_problem(sharing=)` with a shared-minimal gate, and the frontend fitting
    models carry the companion as a `geometry_aux` leaf (`UniformGaussNewtonModel`), so the packed
    compile-once path holds for shared fits (one trace across rebuilt same-rank models). All four
    optimizers run shared on the uniform layer; deterministic trajectories match the ragged shared
    runs, and every iterate stays exactly tied.
  - **Docs**: the user page [`docs/sharing.md`](https://nickalger.github.io/T3Toolbox/sharing.html) (the format, the grouped
    truncation, *what the group spectrum is*, the two geometries, rank machinery, batching,
    uniform, scope — including sharing ≠ symmetry); the design record
    [`docs/contributor/sharing_internals.md`](https://nickalger.github.io/T3Toolbox/contributor/sharing_internals.html); a shared
    section in the CI-doctested getting-started tour; the sharing section of
    `docs/rank_continuation.md`; and the TIED precondition rows in `docs/numerical_contracts.md`.
  - **Weights × sharing** — the combination composes within the existing framework (absorbing keeps
    a tied T3 tied iff the group Tucker weight vectors are equal; TT-bond weights never touch the
    factors; `from_t3svd(x, sharing=…)` builds group-equal weights; the weight algebra preserves
    group-equality), so the only addition is the non-enforcing compatibility checker:
    `T3Weights.has_shared_tucker_weights(sharing, rtol=)` and the `UT3Weights` twin (masked
    content), with `t3_tucker_weights_sharing_residual` / `t3_tucker_weights_shared` (+ `ut3_*`) in
    `backend.sharing`. Nothing gates — absorbing group-unequal weights legitimately unties.
  - **Example**: `examples/fit_shared_factors_jetted_probes.py` — a groupwise-symmetric five-mode
    target (two Hilbert tensors coupled by a random matrix; two sharing groups of different mode
    sizes) fit from noisy probe-derivative jets, running the SAME rank-continuation fit shared vs
    unshared: tying the factors the target's symmetry justifies reaches ~35% lower true error with
    ~37% fewer parameters before overfitting.
  - **Entering the format is the geometry's job.** `shared(...).frame(x)` ties an untied `x` first,
    silently, by the per-group mean — so an untied initial guess is a non-event for the optimizers, and
    the slow drift a long run of low-precision first-order steps can produce is absorbed at the next
    frame. An already-tied point is a bitwise fixed point, so the ordinary path is unchanged. The
    uniform layer gets the same route without a round trip through ragged:
    **`ut3_tie_tucker_factors`**, the twin of `t3_tie_tucker_factors` (garbage-transparent, so it needs
    no masking; masks and TT cores untouched). The shared **corewise** retraction ties the *sum* rather
    than aliasing one mode's copy of it, which makes it total: `mean_i(U_i + V_i) = mean_i(U_i) +
    mean_i(V_i)`, so an untied tangent (always handled) and an untied base point both land on the
    shared set with nothing silently discarded. The TIED-tangent precondition is now one backend
    checker — `fv_tied_variations_residual` / `ufv_tied_variations_residual`, a single **global
    Frobenius** ratio **per stack element** — replacing two hand-rolled formulas that disagreed between
    the ragged and uniform paths and collapsed the whole stack into one scalar (so one untied stack
    element could hide behind many tied ones).
  - Backend surface in `backend.sharing` (`validate_sharing`, `t3_sharing_residual`,
    `t3_tucker_factors_shared`, `t3_tie_tucker_factors`, `SharedFrameData` +
    `fv_shared_frame_data`, the tied post-passes) and `backend.t3_svd.t3_share_tucker_factors`.
    Safe mode checks tied factors at shared entry points; full shared rank is a diagnostic, never a
    precondition (rank-continuation restarts legitimately sit below it).

- **The grouped-einsum interpreter `backend.contractions.contract`** — one general entry point for
  every grouped contraction: `contract('WCa,Caib,WCi->WCb', *operands, len_W=...)`. Standard einsum
  strings where an UPPERCASE letter is a *group* of zero or more axes (`W` probe stack, `K` tangent
  stack, `C` frame stack, …); group sizes are solved exactly from the operand ndims (identifiability
  is decided from the subscripts alone — a call site either always needs a `len_<G>` supplement or
  never does, and the error names precisely what is missing); groups expand into fresh single-axis
  letters and one ordinary einsum runs on the operands as given. **No reshape ever happens**, so
  every sub-axis of every group is shardable (compiler-verified across the whole library vocabulary)
  and fusing two groups is inexpressible. numpy keeps the greedy pairwise BLAS path (computed on the
  grouped string); jax gets a single fused einsum.

- **Weighting (edge weights)** — diagonal weights on the internal edges of a T3, as a lightweight data
  format plus `absorb` into cores, in **both** the ragged and uniform representations. Two classes per
  layer, because a tensor and a tangent have genuinely different edges:
  - **`T3Weights` / `UT3Weights`** weight a Tucker tensor train **as a tensor** (`tucker[d]`, `tt[d+1]` —
    exactly the shape `t3svd` returns, so the singular values *are* the canonical weight object).
  - **`T3FrameWeights` / `UT3FrameWeights`** are a **metric on a tangent's coordinates** (`up`/`down`/
    `left`/`right`, each `len=d`) — the Grasedyck–Kramer preconditioner — absorbed into the variation
    cores with the frame left orthonormal, so they are `O(ranks)`.
  - Operations on all four: `absorb_weights`, `weighted_norm` / `weighted_inner`, `reciprocal` / `sqrt`,
    and `concatenate` / `kronecker` (the `+` / `⊙` duality: ranks add / multiply). Constructors
    `from_t3svd` / `from_ut3svd` and `from_t3weights` / `from_ut3weights`, plus ragged↔uniform
    conversions for both weight types.
  - The frontend free functions carry the family prefix — `t3_absorb_weights`, `ut3_absorb_weights`,
    `fv_absorb_weights`, `ufv_absorb_weights` (+ `t3_`/`ut3_weighted_norm` / `_weighted_inner`) — and the
    whole surface is exported from the package root. Docs: `docs/weighting.md`; design records:
    `docs/contributor/weighted_internals.md`.

- **Regularization on the fitting objective** — `regularizer=` on every optimizer
  (`gradient_descent` / `mc_sgd` / `adam` / `newton_cg`) and on the six model factories, minimizing
  `½‖ω⊙(S(x) − y)‖² + ρ(x)`. Shipped implementation: `IdentityRegularizer(λ)` = `½λ‖x‖²` — a
  Hilbert–Schmidt ridge on `MANIFOLD`, weight decay on `COREWISE` — composing with every optimizer,
  sampling kind, geometry and representation (ragged **and** uniform), with `λ` auto-scaled by
  `batch/n` in the minibatch steps so the stochastic objective is an unbiased estimate of the full
  one. Extensible through the small `Regularizer` protocol in `backend/regularization.py`. Docs:
  `docs/fitting_and_optimization.md` §4.9; example `examples/fit_hilbert_regularized.py`
  (denoising, with λ chosen by held-out validation).

- **Per-mode residual weighting** — the fitting layer's residual weight `ω` generalizes from a
  per-order vector to an `ω[mode, order]` matrix, owned by the sampling kind: `probe_model(weight=)`
  takes a length-`d` per-mode vector and `probe_derivatives_model(weight=)` a `(d, order+1)` matrix
  (probe is the only kind with a per-mode axis, so `apply`/`entries` stay per-order). A bare vector
  is still read as per-order, so existing calls are unchanged. Docs:
  `docs/fitting_and_optimization.md` §4.6; example `examples/fit_per_mode_weight_probes.py`
  (inverse-noise weighting of a noisier mode).

- **Newton-CG diagnostics** — `newton_cg(..., verbose=True)` prints a per-iteration block (objective
  and gradient norms, CG statistics, line search, ρ, wall time) plus a per-`(mode, order)`
  relative-error table, with an optional held-out validation column via `val_sample=` / `val_data=`;
  the same records are returned in `stats['diagnostics']` and `stats['history']`, and a regularized
  run splits the objective as `obj = misfit + reg`. Backend-owned
  (`backend.optimizer_display.make_newton_display` + a `callback=` hook), so a raw-`.data` user gets
  the identical display; ragged and uniform. Example `examples/fit_probe_display.py`.

- **Newton-CG warm-start controls** — `g0norm_newton` / `g0norm_cg` pin the reference `‖g₀‖` that the
  Newton stopping test and the CG forcing term are measured against (the computed initial norm is
  misleadingly small after a rank-continuation warm start; `g0norm_newton` also feeds CG unless
  `g0norm_cg` is given), and `cg_forcing_power` (default `0.5`) trades CG iterations per Newton step
  against the number of Newton steps. `NewtonInfo.g0norm` reports the effective reference. Docs:
  `docs/fitting_and_optimization.md` §5.

- **`chunk_size` for the probe-derivative transpose** — the `𝒥ᵀ` variation assemblies are computed in
  chunks over the probe stack `W`, trading recompute for peak memory: `chunk_size` (default `100`,
  `None` = dense) threads through the whole transpose chain and both `T3Tangent` /
  `UT3Tangent.probe_derivatives_transpose`, and the optimizers accept `chunk_size='auto'` (the
  default), which sizes it from `x0`'s shapes. The sizing helpers
  `backend.sampling_derivatives.estimate_chunk_size` / `max_chunk_size_within` are eager (outside
  `jit`), measure the per-row cost by lowering the real kernel rather than estimating it
  analytically, and take an `n_shards=` for per-device sizing and a `stack_shape=` for a batch of base
  points (the frame stack `C` multiplies the assembly but not an absolute byte budget, so omitting it
  on a stacked frame would make `max_chunk_size_within` return a chunk up to `prod(C)` times too
  large). Docs: `docs/chunking.md`.

- **Recurrence/scan jets are now the standard derivative path** — the pushthrough, combine and
  variation-assembly jets are computed by affine two-term recurrences and order-scans rather than by
  contracting the dense binomial `trs` tensor. The lean forms own the canonical names
  (`compute_mu_jets`, `compute_eta_jets`, `compute_{sigma,tau}_jets`, `compute_deta_jets`, the tilde
  twins, and `assemble_{tt,tucker}_variation_jets`); the dense forms remain public as the `*_trs`
  reference twins (numerically equal, and the test oracle). Under `jit` on the uniform layer this is
  a large memory win at unchanged accuracy — measured at rank 128, `W`=32000: ~14–28× less XLA
  temporary for the `eta` jets and 168 GB → 2.63 GB (64×) for the TT-core variation assembly.
  *(Not all of them, as shipped: several kernels kept dense `trs` contractions until 2026.3.0 -- see there.)*

### Changed

- **BREAKING: the backend `optimizers.GeometryOps` protocol** gains an optional `precompute` slot
  (`frame -> geometry aux`, `None` for the existing geometries), and `project`/`retract` take a third
  argument (`(frame, variations, aux=None)`). `Problem.local_model` builds the aux once per Newton
  step (a `LocalModel.geom_aux` leaf field beside `sweep`) and passes it to `project`/`retract`; the
  frontend `GaussNewtonModel` mirrors it as a `geometry_aux` leaf. Migration for custom `GeometryOps`:
  accept (and ignore) `aux=None` in `project`/`retract`; the shared geometries use the slot to compute
  their per-frame SVD companion once per local model instead of once per CG matvec.

- **The `Regularizer` protocol threads the geometry aux**: `gradient`/`hessian`/`quadratic` gain an
  `aux=None` parameter (the per-frame geometry companion, e.g. the SF-T3 `SharedFrameData`), and
  every model/`LocalModel` call site passes its stored companion — closing the one seam where a
  regularized *shared* fit rebuilt the companion per CG matvec. Custom `Regularizer`
  implementations: accept (and may ignore) `aux=None`. Design record:
  `docs/contributor/precompute_and_caching.md` (the precompute/caching principle and audit).

- `backend/common.py` gains `prefix_mask` (the boolean prefix indicator shared by every uniform prefix
  structure) and now hosts `require_concrete_masks`, which moved from `backend/ut3_masking.py` — it is
  infrastructure for the uniform *mask-representation contract*, not part of any one object family.

- **`use_jit=True` now converts its inputs to jax instead of silently running eager.** Previously the
  flag was accepted but ignored unless `x0` / `sample` / `data` were already jax arrays, so a "jit"
  run could be an eager one (and a meaningless benchmark). Requesting jit is now taken as opting into
  jax-world precision: `x0`, `problem.sample` and `problem.data` are moved onto jax, the result comes
  back **jax-backed** (float32 unless `jax_enable_x64` is set), and the call **raises** if jax is not
  installed. `use_jit` is also now an explicit keyword on `newton_cg` / `mc_sgd` / `adam` rather than
  arriving through `**kwargs`. Docs: `docs/fitting_and_optimization.md` §4.5.

### Fixed

- **A `GaussNewtonModel` built from a parameterized sampling kind recompiled on every rebuild.** The
  model carries its `SamplingKind` as jax pytree `aux_data`, and jax keys its compilation cache on the
  aux; the derivative kinds and the weighted probe kind are built per model out of fresh closures, which
  under dataclass field equality never compare equal. So the documented "roll your own optimizer"
  pattern — rebuild the model at each outer point, `jit` a function of it — paid a full recompile every
  step (measured: 3 traces for 3 rebuilds, against 1 for the `apply`/`entries`/`probe` singletons).
  `SamplingKind` now compares on a value `identity` (name, order, residual weight, `chunk_size`) rather
  than on its closures, so a rebuilt kind with the same parameters is the same cache key while a
  genuinely different one still gets its own compilation. The uniform model already did this through its
  value-hashed aux; the ragged twin now matches, and both are pinned by regression tests.
- `backend.fv_conversions` ignored `squash_tails=False` — the parameter was shadowed inside the
  function, so the tails were squashed regardless of what the caller asked for.
- The uniform frame/variation entry points (`ufv_apply_frame_masks`, `ufv_apply_variations_masks`,
  `ut3frame_to_t3frame`, `ut3variations_to_t3variations`) accepted **traced** masks and failed deep
  inside jax with a `TracerArrayConversionError`; they now call `require_concrete_masks` and raise the
  actionable message, like the plain-layer entry points already did.

### Removed

- **BREAKING: the ~104 named contraction functions in `backend.contractions`**
  (`WCa_Caib_WCi_to_WCb`-style), replaced by the `contract` interpreter above. Migration is
  mechanical: the function name is the subscripts string (`X_Y_to_Z(a, b)` →
  `contract('X,Y->Z', a, b)`), and the trailing `n_probe` / `n_frame` arguments become
  `len_W=` / `len_C=` keywords. Numerically identical (each named function was verified equal to
  its `contract` call over an empty/single/multi-axis block-shape matrix before removal).
- The old parked weighted layer (`weighted_tucker_tensor_train.py`, `backend/wt3_operations.py`, the
  `wt3_` prefix, and the broken `absorb_weights_into_tangent_cores`), superseded by the above.

## [2026.0.0] — 2026-07-13

The first public release — the initial public surface:

- The **Tucker tensor train (T3) format** — arithmetic with dense-tensor semantics,
  orthogonalization, minimal ranks, T3-SVD, save/load, batching on every operation.
- The three **sampling operations** (`entries` / `apply` / `probe`), their symmetric
  directional derivatives, and the ambient/corewise/tangent transposes.
- The **fixed-rank T3 manifold**: orthogonal frame + gauged variations, tangent vectors,
  gauge projections, retraction, and the `MANIFOLD` / `COREWISE` geometries.
- **Least-squares fitting** from any sampling operation or its derivatives (Gauss-Newton
  models) with four optimizers (`gradient_descent`, `mc_sgd`, `adam`, `newton_cg`).
- The **uniform layer**: supercores + boolean rank masks mirroring the whole stack, for
  `jax.lax.scan` vectorization and compile-once `jit` (optimizers included).
- **NumPy / JAX** backends with dispatch inferred from input array types; **safe mode**
  for numerical-precondition checking.
