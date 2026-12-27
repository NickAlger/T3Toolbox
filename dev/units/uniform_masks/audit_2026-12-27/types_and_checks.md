# Types and checks: frames, tangents, core-space vectors, geometries, old against new

Commit dc3fade99, 2026-12-27. Read-only: the repository was not changed. `t3toolbox/uniform/tucker_tensor_train.py` is left out (another audit, `checkers.md`).

Files: **UTV** `uniform_tangent_vectors.py`, **CV** `corewise_vectors.py`, **MF** `manifold.py`, **UTTT** `uniform_tucker_tensor_train.py` (old); **tv** `uniform/tangent_vectors.py`, **ts** `uniform/tangent_sampling.py`, **cw** `uniform/corewise_vectors.py`, **mf** `uniform/manifold.py` (new).
**[run]** means that I ran the call on both sides, or checked the property. "Read" means that I concluded it from the code.

## In short

- 119 pairs compared: 57 with nothing to report, 17 low, 41 medium, 4 high. The signatures were compared by script, `Spec` by `Spec`; about 400 calls, most of them wrong ones, were run against both sides.
- The functions of (arrays, masks) are in good order. Masks of another width, length, stack, dtype or class are refused at every call, as the old constructor refused them. Every stated numerical property is checked, and samples are checked the same.
- 14 weakenings have no good reason (W1 to W14). Most are one or two lines each.
- 4 weakenings follow from holding the masks apart (S1 to S4). The one to know about: **in unsafe mode and under `jit`, vectors at frames of different ranks now combine without an error.** The old layer refused that in every mode.
- Wrong slots at the right widths cannot be detected in principle. Where an orthonormal frame is required, the check catches every case that changes the result but one: an **up** slot left out (section 2).
- No new precondition or limitation is proposed.

## 1. Weakenings without a good reason, most serious first

### W1. `shared(COREWISE, s).inner` and `.norm` do not check that the groups fit (mf:552, mf:568). High
Calls [run], on a T3 of shape (5, 5, 6): `sharing=(0, 1, 1)` (sizes 5 and 6 in one group), `(0, 0)`, `(0, 0, 1, 1)` (wrong number of labels), and masks that differ within a group.
- Old: `ValueError` for each, in every mode (`_groups`, MF:1459 and MF:1474).
- New: a number for each. `riesz`, `retract`, `randn` and `base_point` of the same geometry do refuse them.
- Suggested: if `self.sharing is not None`, call `self._groups(v.shape, _masks_over_the_stack(v, masks)[0])`, as `_tied_coordinates` does.
- The shared *manifold*'s `inner` and `norm` check no groups in the old code either [run]. That is no weakening.

### W2. `UT3FrameSupercores.stack` and `.concatenate` take old `UT3Frame` objects and drop their masks (tv:169, tv:156). High
Call [run]: `ut3.UT3FrameSupercores.concatenate((old, old))` with bundled frames returns a `UT3FrameSupercores`; `stack` too.
- Old `concatenate` named the class and the conversion (`_require_pieces`). Old `stack` failed on a foreign object, with a raw `AttributeError`.
- New: ragged frames, tangents and points give a raw `AttributeError`.
- Suggested: the class check that `_AtFrame._of_this_class` (tv:270) already does, on the frame class too.

### W3. `stack_tangents` does not look at the masks (tv:996). Medium
Call [run]: `ut3.stack_tangents((u, v), masks)`, both at the same frame object, with masks of twice the width, of integers, of another stack, one mode short, or a `UT3Masks`.
- Old: masks like these could not be on a frame; its constructor raised `ValueError` or `TypeError`.
- New: returns the stack. The arrays are right, but the mistake surfaces later, elsewhere. Where the frames are two objects, the refusal names `ufv_apply_frame_masks`; a tuple of masks gives `AttributeError`.
- Suggested: match each leaf in a small private function whose signature states it, and drop the `_require_equal_frames` call by hand. Tried [run]: it refuses all of the above, a ragged leaf and another frame, and accepts `None` and covectors.

      def _at(first: Annotated[UT3FrameSupercores, Spec(frame='F')],
              v: Annotated[Union[UT3TangentSupercores, UT3CotangentSupercores], Spec(frame='F')],
              masks: Union[UT3FrameMasks, None]):
          match_types(_at, locals(), who='stack_tangents')
          safety.check_numerical_properties(_at, locals())

  The second refusal starts with the name `_at`, since the checker has no `who=`. The present test that all leaves have one class and one stack `K` stays.

### W4. The type of `incoming_right` in a probe is false (ts:97, ts:232). Medium
- Old (UTV:2203, UTV:740): `Literal['ones']`, with the comment "not 'open': PackedVectors has no place for an open right leg, a limitation".
- New: `Literal['open', 'ones']`, and `_require_right_leg_closed` then raises [run]. The refusal of any other wrong value now lists `'open'` as allowed.
- The three corewise probes have the same false type, in the old code too: cw:386, cw:504, cw:624.
- Suggested, for all five: the old `Literal` and comment, `notes={..., 'incoming_right': _NO_OPEN_RIGHT_LEG}`, and no second check.

### W5. Methods inherited from the private bases have no annotated return. Medium
12 methods stated a type and now state none. Section 4 lists them and says what the language can do.

### W6. Properties of returns that are gone. Medium
All are true: asked with `tests/_properties.py` (its test of the gauge calls the library's `is_gauged`; that of the ranks, `compute_minimal_ranks`) on 240 points (stacks, varying ranks, legs up to 3, gaps in the masks of `x`, junk) [run].

| New | Gone | Held |
|---|---|---|
| `base_point_to_ut3` tv:625 | `minimal ranks if self` | 150 of 150 with a minimal frame |
| `MANIFOLD.retract` mf:133 and the shared one mf:358 | `minimal ranks if x` | 150 of 150 (the shared one by reading) |
| `COREWISE.base_point` mf:516, `.retract` mf:583 | `minimal ranks if x` | 144 of 144 each |
| `as_tangent` tv:362 | `gauged` | 240 of 240, and 40 of 40 at frames with gaps |
| `normalized` tv:1091 | `gauged if self` | the same |

- Ranks are now a matter of the masks, so the first four go there: `minimal ranks(N[i]) if masks`. The language takes this, with a frame's masks as the condition [run].
- `COREWISE.base_point` must first spell out its returned `UT3Supercores`: `N` is not found where the class is named alone (`SyntaxError` [run]).
- For the last two the docstring says it, the signature does not: `Spec(frame='F', properties='gauged')` and `gauged if v`.

### W7. `reverse` and `segment` of a frame do not say that it stays orthonormal (tv:128, tv:140). Low
- Old: `orthonormal frame if self` (UTV:506, UTV:551). True: 240 of 240, and 40 of 40 with gaps [run]. For `reverse` the docstring says it; for `segment` nothing does.
- It holds on the slots of the moved masks, which are not in the call. `t3toolbox` states such properties elsewhere, but the test tool may misread `if self` for an object without `.data` (`checkers.md`, section 4, obstacle 2). A trailing comment is the cheap way.

### W8. `zeros` does not match its arguments (tv:289, cw:93). Medium
Calls [run]:

| Argument | Old | New |
|---|---|---|
| a ragged frame or point, `None`, a vector | "frame must be a UT3Frame; got a T3Frame" | `AttributeError: ... has no attribute 'nU'` |
| `stack=3` | "must be a sequence of integers; got an int" | `'int' object is not iterable` |
| an old bundled T3, for the core-space class | - | accepted; the zeros have the right shape |

Suggested: `match_types(..., who='%s.zeros' % cls.__name__)` first, as the old ones. For tv:289 also `frame='F'` on the frame (and on the return, section 4).

### W9. The stack of the masks beside core-space vectors is only in a comment (cw:174, cw:191, cw:208, mf:528, mf:552, mf:568). Medium
- New: vectors have the stack `S`, the masks `C`, and "a stack C that S ends with" is a comment.
- `COREWISE.riesz(g, masks)`, unshared, accepts masks of any stack [run]. The others refuse, by a helper: "coordinate stack (3, 2) does not end with the frame stack (3,)", which names no function.
- The language can state it. With `(d,)+K+C+...` on the vectors and `(d,)+C+...` on the masks, the matcher accepts right calls, also with `masks=None` (it then returns `K+C` as one), and refuses another stack by name [run]. The return is `K+C`, as it was.

### W10. `v + w`, `v - w` of core-space vectors: `other` is unannotated (cw:111, cw:114). Medium
Old: the class with its shapes (CV:577). New: nothing, though the call checks class and layout by hand. Suggested: `other: '_CorewiseCoordinates'  # of this class` and `match_types` after the class check. The class's letters say all that `_combined` compares.

### W11. `tangent_squash_tails` lost `space='X'` on its coordinates (tv:865). Low
Old: UTV:2036. Every other tangent spelled out has it.

### W12. `real=` missing. Low
- `UT3FrameSupercores.supercores` (tv:70); old UTV:655.
- The singular values of `t3svd_orthogonal_representations` (tv:592): old `real='(mm[i],)'`, `real='(mk[i],)'`, and `ut3.t3svd` still states them. True: zero outside the masks of the T3-SVD, 240 of 240 [run].

### W13. `stack` of tangents with different `K` (tv:260). Low
Old named "the same padded widths, mode sizes and stack K". New gives numpy's "inhomogeneous shape" [run], though the comment on `tree` asks for one `K`. Suggested: add the stack to `_one_layout`. That would also name frames with different stacks `C`, which neither version does.

### W14. Messages that lost the way out. Low
| Call [run] | Old said | New |
|---|---|---|
| a frame that is not orthonormal | make one with `MANIFOLD.base_point(x)` or `ut3_orthogonal_representations(x)` | gives the deviation and asks about the masks (better), but not how to make one |
| `v + x`, `v * x`, core-space vector and T3 | the point is `COREWISE.retract(x, v)`; the tensor is `x.pushforward(v)` | `v + x` names `pushforward` only, `v * x` nothing |
| ragged and uniform in one call | both layers, and the conversion each way | "z must be a UT3Supercores; got a TuckerTensorTrain" |
| `project_ambient(..., left_boundary=vector)` | to close a leg first, squash `z` | a shape message |
| `UT3Masks` for a frame's masks | "must be a UT3FrameMasks; got a UT3Masks" | a list of all the patterns of the four masks. A tuple does get the short message |
| `frame_allclose(f, g, masks, atol=None)`, and for points | 0.0 | raw `TypeError`. The annotation is now `float`, so this may be meant |
| `shared(shared(...))` | "already shared; share the base geometry" | "takes ut3.MANIFOLD or ut3.COREWISE" |

## 2. Weakenings that follow from masks held apart

A good reason, but a user should know them.

- **S1. Frames of different ranks, unsafe mode or `jit`** (`tangent_add`, `cotangent_add`, the dots, `inner`, `pair`, `allclose`, `retract`, `stack_tangents`). Old: `ValueError` from the masks, in every mode. New: safe mode refuses by comparing the numbers; otherwise `inner` gives 5948.7, `tangent_pair` gives -1e22, `tangent_add` a vector [run]. One set of masks is given, so there is nothing to compare. `docs/type_patterns.md` says that `match_types` decides in every mode "that arguments at one frame `F` have one structure"; of the new classes that now covers sizes only.
- **S2. A core-space vector made at a point of other ranks** (`coordinate_dot`, `pair`, `pushforward`, `COREWISE.retract`, the `corewise_tangent` and `corewise_hessian` functions). Old: `ValueError` in every mode. New: computes, in safe mode too [run]. Its unused slots may hold anything, so no check can tell. `from_t3corewisetangent` still refuses: a ragged vector has its ranks.
- **S3. Pieces that do not fit** join in `UT3FrameSupercores.concatenate` and its siblings. `UT3FrameMasks.concatenate` refuses the seam, and the docstrings say so. The same holds for `frame_allclose` and `base_point_allclose` of frames with other masks: refused before, compared at one set now [run].
- **S4. Masks do not cross `jit`**, as an argument or in a returned pair: `TypeError` from jax. Bundled, they went through as static data. Closing over them and `static_argnums` work [run]. A traced mask gives numpy's raw `TracerArrayConversionError` in both, since the class is shared.

### Wrong slots, right widths: what happens to be caught [run]

One slot changed in the masks of an orthonormal frame, on 25 random frames, then `MANIFOLD.norm` in safe mode. "Junk" and "zeros" say what the unused slots hold.

| Mask | A used slot left out | An unused slot added |
|---|---|---|
| down | refused | refused |
| **up** | **no error, wrong number** | refused |
| left, bonds 0 to d-1 | refused | refused, but the leg `left[0]` over zeros: no error, same number |
| left, bond d | no error, same number (nothing reads it) | refused |
| right, bond 0 | no error, same number | refused |
| right, bonds 1 to d | refused | refused, but the leg `right[d]` over zeros: no error, same number |

The up slot cannot be caught: the up cores that remain are still orthonormal, and the frame is a valid frame of lower up rank.

**Functions that state no numerical property catch nothing.** With one slot left out, or the masks of another vector, these give a wrong number without an error: `tangent_to_dense`, `tangent_coordinate_norm`, `tangent_coordinate_dot`, `tangent_to_ut3`, `gauge_residual`, `tangent_entries`, `tangent_apply`, the transposes, `base_point`, and **`MANIFOLD.retract`: with the masks of another point the norm of the result was 0.0 for 22.0**. That one stands in the inner loop of an optimizer. It depends on the tensor `p + v` only, so asking for an orthonormal frame there would be a precondition the mathematics does not need. `base_point_is_consistent` is no substitute: its residual was 0.0 at the masks of another point, where little or nothing was left of the tensor. The shared `retract` does need an orthonormal frame, and checks it.

`UT3FrameMasks` itself accepts integers, `None` and masks of different lengths [run]. The old frame refused such masks when it was made, the new functions at the first call. A `validate`, as `checkers.md` proposes for `UT3Masks`, would refuse them at once.

## 3. Functions without `match_types` or the numerical checker

Found by script. Of the **public functions** of the four modules only `stack_tangents` lacks it (W3). Among the methods and helpers:

| Where | Arguments unchecked | |
|---|---|---|
| `UT3SharedManifoldGeometry.inner`, `.norm` mf:341, mf:350; `UT3CorewiseGeometry.inner`, `.norm` mf:552, mf:568 | none: one line to a function that checks | messages name `coordinate_dot` or `UT3ManifoldGeometry.inner`; W1 |
| `_Coordinates.zeros` tv:289, `_CorewiseCoordinates.zeros` cw:93 | all | W8 |
| `UT3FrameSupercores.stack`, `.concatenate` tv:169, tv:156 | the class of the pieces | W2 |
| `_AtFrame.stack`, `.concatenate` tv:260, tv:244 | class checked by hand; `K` not | W13 |
| `__mul__`, `__truediv__` tv:300, tv:312, cw:117, cw:128 | number checked by hand, as in the old; `match_types` would do both | low |
| `_CorewiseCoordinates.__add__`, `__sub__` cw:111, cw:114 | by hand | W10 |
| `reverse`, `segment`, `unstack`, `copy`, `to_jax`, `sum_tangents` and the like | only `self` and integers | nothing to check |

**The numerical checker** is called wherever an argument states a numerical property. Where only `frame='F'` stands on one argument (`tangent_apply_masks`, `tangent_unit`, the transposes, `as_tangent`) there is nothing to compare. The four one-line members above rely on the function they call.

**Read before it is matched**: the 6 functions of ts and the 9 sampling functions of cw compute `_sample_notes(v.shape, ...)` before `match_types`, so `None` or a ragged object gives `AttributeError`. The old methods did the same when called unbound [run]. But there a ragged object brought its own method, so in practice this is new.

**Private helpers without annotations**, where the old twin had them or checked something:

| Old | New | Difference |
|---|---|---|
| `_require_equal_frames` UTV:892, annotated | tv:420, unannotated | same check, on the masks given |
| `_require_orthogonal_frame` UTV:901, annotated | tv:429, unannotated | same check, better message but for the way out |
| `_check_same_frame` UTV:1650 | gone: `match_types` and the checker | S1 |
| `_check_same` CV:549 | `_combined` cw:102, unannotated | ranks not compared: S2 |
| `_require_at_point` CV:905 | gone: `match_types` | S2 |
| `_flatten_leaves` UTV:1515, `_require_pieces` (`tangent_vectors.py:813`) | `_of_this_class` tv:270 | better on ragged leaves (old: "not iterable"); not used for frames (W2) |
| `UT3Frame._stacked` UTV:712 | `_one_layout` tv:177, unannotated | better: compares the widths too |
| `_packed_frame` UTV:1482, `_ragged_coordinates` UTV:1499, `_coordinate_masks` UTV:911, `_masked_coordinates` UTV:928, `_squashed` UTV:158 | `_from_ragged` tv:468, `_to_ragged` tv:474, `_over_stack` tv:1061, `_masked` tv:415, `_squashed` tv:835 | the return types are gone |
| `_companion` MF:859, `_require_partition` MF:847 | mf:303, `_groups` mf:258 | same checks. The masks of a group are compared after the numerical checks, so in safe mode the refusal says "not orthonormal" and not "masks must be equal within a sharing group" [run]. Ragged companion: `ValueError` for `TypeError`. `_companion`'s annotations (`point='X'`) are gone |
| `_require_tied_vector` MF:1008 | inline in `retract` mf:358 | same |
| `_project_ambient_uniform` MF:246, `_transport_uniform` MF:280 | `_ambient` mf:44, `_transported` mf:51 | the parameter types are gone; the callers state them |
| `_layer` MF:141 | not needed | W14 |

Constructors: `UT3FrameSupercores`, `UT3BasePointSupercores`, `UT3TangentSupercores`, `UT3CotangentSupercores` and the two core-space classes refuse what the old ones did (every wrong construction I tried [run]), but for the masks. Better than the old: one array or `None` for the pair of coordinates is named, and mode sizes `(4.7, 5, 6)` or `'456'` for a core-space vector, which the old one truncated, are refused.

## 4. Methods inherited from the private bases

| New | Old annotation of the return | New |
|---|---|---|
| `_AtFrame.reverse` tv:230 | UTV:1768, 1227: 11 `Spec`s for the arrays and masks with new letters, `orthonormal frame if self, prefix masks if self`, the comment on the letters | none |
| `_AtFrame.segment` tv:234 | UTV:1791, 1276: the same, of length `e` | none |
| `_AtFrame.concatenate` tv:244 | UTV:1815, 1301: the class, "of this class, at the largest padded widths" | none |
| `_AtFrame.stack` tv:260 | UTV:1873, 1219: the class | none |
| `_AtFrame.to_jax`, `to_numpy`, `copy` tv:220-226 | UTV:1617-1625, 1089-1097: the class, "of this class" | none |
| `_AtFrame.unstack` tv:254, `_Coordinates.unstack_tangents` tv:335 | a comment | a comment |
| `_Coordinates.zeros` tv:289 | UTV:1721: `Spec(frame='F')`, "of this class" | none |
| `_Coordinates.__mul__`, `__truediv__`, `__neg__` tv:300-319 | UTV:1684, 1697, 1705: `Spec(frame='F')` on `self` and return | none |
| `_Coordinates.sum_tangents` tv:328 | UTV:1826: `Spec(frame='F')`, all arrays spelled out, the coordinates with the stack `T`, "K + C without the summed axes of K" | none; the stack is said nowhere but in the docstring |
| `_CorewiseCoordinates`: `to_jax`, `to_numpy`, `copy`, `zeros`, `+`, `-`, `*`, `/`, `-v` cw:83-134 | none, or the comment "of this class" | the same, but the comment is missing on `+`, `-`, `to_jax`, `to_numpy`, `copy` (also missing in the old for the last three) |

**Can the language state it on a base class?** Tried [run]:

| Base | Outcome |
|---|---|
| `_Coordinates` as it is, a plain class | the shapes can be written out; `Spec(frame='F')` or a property raises `SyntaxError`: it must stand beside a dataclass |
| `_Coordinates` as a frozen dataclass with the fields `frame` and `coordinates`, which the two subclasses restate with their space, as the old base was | everything works: `frame='F'`, properties, spelled-out arrays, `self` matched, and `match_types(..., who='%s.zeros' % cls.__name__)` with good messages |
| `_AtFrame` with the one field `frame` | `frame` and the properties of the frame can be stated, and the frame's new shapes. The pair cannot, since its field is `centers` in one subclass and `coordinates` in the others |

So the second row serves the vectors and covectors. For `reverse` and `segment`, the shapes of the pair need the methods on two classes, or the point and the vectors to write out their own signatures around the shared code, as the old file did. That "of this class" means the subclass is a comment in either case. No extension of the language is needed.

## 5. Where the new code states or checks more

- `squashed if ...` on the masks of `from_t3*` and `base_point_to_ut3`; `prefix masks if masks` in `tangent_squash_tails`. True on 90 random points and vectors [run].
- The shapes of `v` in `pushforward` and `pushforward_boundaries`; the return of `from_t3corewisetangent`; the attaching matrices of `project_ambient` in the signature itself; the widths after `orthogonal_representations`, `segment` and `retract` (confirmed on 240 points [run]).
- Closed legs: widths are written as widths (`rL`), and the comment speaks of slots.
- `stack` of frames compares the widths. `v * None` and `v * x` are refused by name. `tangent_coordinate_norm` matches its argument.

The only false statement I found is the `'open'` of W4.

## 6. Complete tables

U: "wrong slots, right widths", section 2. `_AtFrame*` and `_Corewise*` stand for the old private bases `_UniformCoordinatesAtFrame` and `_UniformCorewiseCoordinates`. "Same" checks means the same refusals, though the wording may differ. The simple properties (`d`, `N`, `nD`, `shape`, `contains_jax`, `__repr__`, `copy`, `to_jax`, ...) are not listed: their arguments are `self` alone, and what differs in their types is in section 4. Old members without an equivalent (`augmented`, `save`, `data`, `allclose` of core-space vectors, ...) are in part 1 of `old_against_new.md`.

### Frames, points, tangents

| Old | New | Annotations | Checks | Reason for a weakening | Severity |
|---|---|---|---|---|---|
| `UT3Frame.supercores` UTV:655 | `UT3FrameSupercores.supercores` tv:70 | `real=` gone from the four (W12) | nothing to check | none | low |
| `UT3Frame.stack_shape` UTV:312 | `UT3FrameSupercores.stack_shape` tv:110 | same | nothing to check | - | none |
| `UT3Frame.apply_masks` UTV:371 | `frame_apply_masks` tv:671 | same | masks checked at the call and not at construction | masks are apart | none |
| `UT3Frame.orthogonality_residual` UTV:381 | `frame_orthogonality_residual` tv:680 | same | same; wrong slots pass (U) | masks are apart | none |
| `UT3Frame.is_orthogonal` UTV:387 | `frame_is_orthogonal` tv:689 | same | same; wrong slots pass (U) | masks are apart | none |
| `UT3Frame.minimal_ranks` UTV:397 | `frame_minimal_ranks` tv:735 | same | same [run: `sharing` of another length]; wrong slots pass (U) | masks are apart | none |
| `UT3Frame.has_minimal_ranks` UTV:410 | `frame_has_minimal_ranks` tv:749 | same | same; wrong slots pass (U) | masks are apart | none |
| `UT3Frame.tangent_space_dimension` UTV:435 | `tangent_space_dimension` tv:760 | same | same; wrong slots pass (U) | masks are apart | none |
| `UT3Frame.allclose` UTV:445 | `frame_allclose` tv:699 | same | frames of other masks: old `ValueError`, new compares at the one set of masks given [run]. `atol=None`: old 0.0, new raw `TypeError` (W14) | masks are apart; for `atol` none | low |
| `UT3Frame.from_t3frame` UTV:476 | `from_t3frame` tv:441 | states more: `squashed if frame` | same [run] | - | none |
| `UT3Frame.to_t3frame` UTV:492 | `to_t3frame` tv:458 | same: the return in a comment | same; the class is checked by name in both | - | none |
| `UT3Frame.reverse` UTV:502 | `UT3FrameSupercores.reverse` tv:128 | `orthonormal frame if self` gone (W7); masks part: on `UT3FrameMasks.reverse`. The comment on the letters is more correct | nothing to check | masks: apart; the property: only the docstring says it | low |
| `UT3Frame.squash_tails` UTV:521 | `frame_squash_tails` tv:772 | same; widths stated as widths (`rL`), more correct than `sL` | same [run] | - | none |
| `UT3Frame.segment` UTV:545 | `UT3FrameSupercores.segment` tv:140 | `orthonormal frame if self` gone, also from the docstring (W7) | same: an empty piece is refused | none | low |
| `UT3Frame.concatenate` UTV:571 | `UT3FrameSupercores.concatenate` tv:156 | same | **accepts old `UT3Frame`, drops its masks**; ragged: `AttributeError` (W2). Pieces that do not fit: see `UT3FrameMasks.concatenate` | class: none; seam: apart, docstring says so | high |
| `UT3Frame.random_orthogonal` UTV:597 | `random_orthogonal_frame` tv:609 | same | same [run] | - | none |
| `UT3Frame.unstack` UTV:697 | `UT3FrameSupercores.unstack` tv:164 | same | nothing to check | - | none |
| `UT3Frame.stack` UTV:704 | `UT3FrameSupercores.stack` tv:169 | same; the comment says more | **accepts old `UT3Frame`, drops its masks** (W2). Other widths: refused by name, better than old; other stacks: numpy's message in both | none | high |
| `UT3Frame.probe_transpose` UTV:721 | `tangent_probe_transpose` ts:232 | **`incoming_right` allows `'open'` and the call refuses it**; the comment that calls it a limitation is gone (W4) | refused, `ValueError` for `TypeError`, message without the allowed values | none | medium |
| `UT3Frame.apply_transpose` UTV:799 | `tangent_apply_transpose` ts:179 | same | same samples, indices, `c`, orders, legs [run]; `None` or a ragged object: `AttributeError` in both; wrong slots pass (U) | masks are apart | none |
| `UT3Frame.entries_transpose` UTV:847 | `tangent_entries_transpose` ts:143 | same | same samples, indices, `c`, orders, legs [run]; `None` or a ragged object: `AttributeError` in both; wrong slots pass (U) | masks are apart | none |
| `UT3BasePoint.stack_shape` UTV:1061 | `_AtFrame.stack_shape` tv:212 | `C` is now `S`, one property for three classes | nothing to check | shared base class | low |
| `UT3BasePoint.to_ut3` UTV:1131 | `base_point_to_ut3` tv:625 | `minimal ranks if self` gone (W6); states more: `squashed`, the names of the masks | wrong slots pass (U) | none | medium |
| `UT3BasePoint.as_tangent` UTV:1160 | `UT3BasePointSupercores.as_tangent` tv:362 | **`gauged` gone** (W6); the docstring says it | nothing to check | none | medium |
| `UT3BasePoint.consistency_residual` UTV:1182 | `base_point_consistency_residual` tv:649 | same | same; wrong slots pass (U) | masks are apart | none |
| `UT3BasePoint.is_consistent` UTV:1204 | `base_point_is_consistent` tv:658 | same | same; wrong slots pass (U) | masks are apart | none |
| `UT3BasePoint.reverse` UTV:1225 | `_AtFrame.reverse` tv:230 | **no return annotation** (W5): new sizes, `real=`, space, `orthonormal frame if self` | same (an empty piece is refused) | none | medium |
| `UT3BasePoint.squash_tails` UTV:1246 | `base_point_squash_tails` tv:804 | same; widths stated as widths (`rL`), more correct than `sL` | same [run] | - | none |
| `UT3BasePoint.segment` UTV:1272 | `_AtFrame.segment` tv:234 | **no return annotation** (W5): new sizes, `real=`, space, `orthonormal frame if self` | same (an empty piece is refused) | none | medium |
| `UT3BasePoint.concatenate` UTV:1299 | `_AtFrame.concatenate` tv:244 | **no return annotation** (W5) | same class check; the seam is not checked here | return: none; seam: apart, docstring says so | medium |
| `UT3BasePoint.allclose` UTV:1310 | `base_point_allclose` tv:714 | same | frames of other masks: old `ValueError`, new compares at the one set of masks given [run]. `atol=None`: old 0.0, new raw `TypeError` (W14) | masks are apart; for `atol` none | low |
| `UT3BasePoint.from_t3basepoint` UTV:1330 | `from_t3basepoint` tv:480 | states more: `squashed if p` | same (read) | - | none |
| `UT3BasePoint.to_t3basepoint` UTV:1344 | `to_t3basepoint` tv:496 | same: the return in a comment | same; the class is checked by name in both | - | none |
| `_AtFrame*.stack_shape` UTV:1576 | `_AtFrame.stack_shape` tv:212 | `K+C` is now `S`; the docstring says `K`, then `C` | nothing to check | shared base class | low |
| `_AtFrame*.tangent_stack_shape` UTV:1570 | `_Coordinates.tangent_stack_shape` tv:284 | same | nothing to check | - | none |
| `_AtFrame*.__add__` UTV:1665 | `tangent_add` tv:972 | same | another class, `K`, frame: refused. **Unsafe or jit: vectors at frames of other ranks are added; old refused in every mode** (S1) | masks are apart | medium |
| `_AtFrame*.__add__` UTV:1665 | `cotangent_add` tv:1135 | same | as `tangent_add` | masks are apart | medium |
| `_AtFrame*.__mul__` UTV:1681 | `_Coordinates.__mul__` tv:300 | `frame='F'` on `self` and return gone; **no return annotation** (W5) | by hand in both; new refuses `None` better | none | medium |
| `_AtFrame*.__truediv__` UTV:1694 | `_Coordinates.__truediv__` tv:312 | `frame='F'` on `self` and return gone; **no return annotation** (W5) | `v / [1, 2]`, `v / 'a'`: Python's message; old named the class for the list | none | low |
| `_AtFrame*.__neg__` UTV:1703 | `_Coordinates.__neg__` tv:319 | `frame='F'` on `self` and return gone; **no return annotation** (W5) | nothing to check | none | low |
| `_AtFrame*.zeros` UTV:1717 | `_Coordinates.zeros` tv:289 | `frame='F'` gone; **no return annotation** (W5) | **no `match_types`**: ragged frame, `None`, a vector, `stack=3` give raw errors (W8) | none | medium |
| `_AtFrame*.unit` UTV:1741 | `tangent_unit` tv:855 | same | same | - | none |
| `_AtFrame*.reverse` UTV:1766 | `_AtFrame.reverse` tv:230 | **no return annotation** (W5): new sizes, `real=`, space, `orthonormal frame if self` | same (an empty piece is refused) | none | medium |
| `_AtFrame*.segment` UTV:1787 | `_AtFrame.segment` tv:234 | **no return annotation** (W5): new sizes, `real=`, space, `orthonormal frame if self` | same (an empty piece is refused) | none | medium |
| `_AtFrame*.concatenate` UTV:1812 | `_AtFrame.concatenate` tv:244 | **no return annotation** (W5) | same class check, message without the conversion; pieces that do not fit join: old `ValueError` [run] | return: none; seam: apart, docstring says so | medium |
| `_AtFrame*.sum_tangents` UTV:1823 | `_Coordinates.sum_tangents` tv:328 | `frame='F'`, the result's stack `T` gone; **no return annotation** (W5) | same | none | medium |
| `_AtFrame*.unstack_tangents` UTV:1844 | `_Coordinates.unstack_tangents` tv:335 | same: a comment | nothing to check | - | none |
| `_AtFrame*.unstack_frame` UTV:1849 | `_AtFrame.unstack` tv:254 | same: a comment | nothing to check | - | none |
| `_AtFrame*.stack_tangents` UTV:1855 | `stack_tangents` tv:996 | `tree: Sequence` and the return class unannotated | **masks not looked at when the frames are one object** (W3); `()`: `IndexError` in both. Unsafe: as `tangent_add` | none | medium |
| `_AtFrame*.stack_frame` UTV:1870 | `_AtFrame.stack` tv:260 | `tree: Sequence` and **no return annotation** (W5) | class check better than old; other `K`: numpy's "inhomogeneous shape" where old named the stack `K` (W13) | none | low |
| `UT3Tangent.to_ut3` UTV:1948 | `tangent_to_ut3` tv:897 | states more: `mm` | wrong slots pass (U) | masks are apart | none |
| `UT3Tangent.to_ut3_boundaries` UTV:1976 | `tangent_to_ut3_boundaries` tv:930 | same | same [run] | - | none |
| `UT3Tangent.to_dense` UTV:2007 | `tangent_to_dense` tv:945 | same | same; `masks=None` and wrong slots pass (U) | masks are apart; `None` must be written | none |
| `UT3Tangent.squash_tails` UTV:2021 | `tangent_squash_tails` tv:865 | `space='X'` gone from the coordinates (W11); states more: `prefix masks if masks` | same [run] | none | low |
| `UT3Tangent.gauged` UTV:2047 | `gauged` tv:1017 | same | same, message (W14). Wrong slots: caught but for an up slot left out (U) | masks are apart | none |
| `UT3Tangent.gauge_residual` UTV:2078 | `gauge_residual` tv:1042 | same | same; wrong slots pass (U) | masks are apart | none |
| `UT3Tangent.is_gauged` UTV:2088 | `is_gauged` tv:1051 | same | same; wrong slots pass (U) | masks are apart | none |
| `UT3Tangent.coordinate_dot` UTV:2101 | `tangent_coordinate_dot` tv:1071 | same | as `tangent_add`; wrong slots pass (U) | masks are apart | medium |
| `UT3Tangent.coordinate_norm` UTV:2127 | `tangent_coordinate_norm` tv:1082 | same | class now checked by name (old had no call); wrong slots pass (U) | masks are apart | none |
| `UT3Tangent.normalized` UTV:2133 | `normalized` tv:1091 | **`gauged if self` gone** (W6); the docstring says it | as `gauged` | none | medium |
| `UT3Tangent.allclose` UTV:2157 | `tangent_allclose` tv:1101 | same | as `gauged` and `tangent_add` | masks are apart | medium |
| `UT3Tangent.probe` UTV:2190 | `tangent_probe` ts:97 | **as `tangent_probe_transpose`** (W4); the word `J v` is gone | as `tangent_probe_transpose`; wrong slots pass (U) | none | medium |
| `UT3Tangent.apply` UTV:2251 | `tangent_apply` ts:57 | same | same samples, indices, `c`, orders, legs [run]; `None` or a ragged object: `AttributeError` in both; wrong slots pass (U) | masks are apart | none |
| `UT3Tangent.entries` UTV:2295 | `tangent_entries` ts:23 | same | same samples, indices, `c`, orders, legs [run]; `None` or a ragged object: `AttributeError` in both; wrong slots pass (U) | masks are apart | none |
| `UT3Tangent.to_t3tangent` UTV:2391 | `to_t3tangent` tv:521 | same: the return in a comment | same; the class is checked by name in both | - | none |
| `UT3Tangent.from_t3tangent` UTV:2410 | `from_t3tangent` tv:505 | states more: `squashed if v` | same [run] | - | none |
| `UT3Cotangent.pair` UTV:2461 | `tangent_pair` tv:1124 | same | as `gauged` and `tangent_add` | masks are apart | medium |
| `UT3Cotangent.coordinate_dot` UTV:2490 | `cotangent_coordinate_dot` tv:1146 | same | as `tangent_add`; wrong slots pass (U) | masks are apart | medium |
| `UT3Cotangent.allclose` UTV:2500 | `cotangent_allclose` tv:1157 | same | as `gauged` and `tangent_add` | masks are apart | medium |
| `UT3Cotangent.to_t3cotangent` UTV:2522 | `to_t3cotangent` tv:546 | same: the return in a comment | same; the class is checked by name in both | - | none |
| `UT3Cotangent.from_t3cotangent` UTV:2528 | `from_t3cotangent` tv:530 | states more: `squashed if g` | same (read) | - | none |
| `ut3_orthogonal_representations` UTV:2542 | `orthogonal_representations` tv:558 | states more: `squashed`, the widths. That the flag also says the Tucker cores are orthonormal is gone from the comment | same [run]; wrong slots pass (U) | masks are apart | low |
| `ut3svd_orthogonal_representations` UTV:2571 | `t3svd_orthogonal_representations` tv:592 | `real=` gone from the singular values (W12); `t3svd` has it | same | none | low |

### Core-space vectors, and the derivatives of sampling

| Old | New | Annotations | Checks | Reason for a weakening | Severity |
|---|---|---|---|---|---|
| `_Corewise*.stack_shape` CV:499 | `_CorewiseCoordinates.stack_shape` cw:72 | `K+C` is now `S`; the docstring says it | nothing to check | no masks, so `C` is not known | low |
| `_Corewise*.__add__` CV:575 | `_CorewiseCoordinates.__add__` cw:111 | **`other` unannotated**, was the class with its shapes (W10) | class, `K`, sizes refused; other ranks: passes (S2). `v + x` no longer names `COREWISE.retract` (W14) | annotation: none; ranks: apart | medium |
| `_Corewise*.__sub__` CV:590 | `_CorewiseCoordinates.__sub__` cw:114 | **`other` unannotated**, was the class with its shapes (W10) | class, `K`, sizes refused; other ranks: passes (S2). `v + x` no longer names `COREWISE.retract` (W14) | annotation: none; ranks: apart | medium |
| `_Corewise*.__mul__` CV:605 | `_CorewiseCoordinates.__mul__` cw:117 | same | by hand in both; `v * x`: no way out (W14) | - | low |
| `_Corewise*.__truediv__` CV:620 | `_CorewiseCoordinates.__truediv__` cw:128 | same | same [run] | - | none |
| `_Corewise*.zeros` CV:660 | `_CorewiseCoordinates.zeros` cw:93 | same | **no `match_types`**: ragged, `None`, `stack=3` give raw errors; an old bundled T3 is taken (W8) | none | medium |
| `UT3CorewiseTangent.coordinate_dot` CV:764 | `coordinate_dot` cw:174 | `K+C` is now `S`, the tie to the masks' `C` a comment (W9) | masks of another stack: refused, by a helper that does not name the function (W9). Vector of other ranks passes (S2) | stack: none; ranks: apart | medium |
| `UT3CorewiseTangent.coordinate_norm` CV:832 | `coordinate_norm` cw:191 | `K+C` is now `S`, the tie to the masks' `C` a comment (W9) | masks of another stack: refused, by a helper that does not name the function (W9). Vector of other ranks passes (S2) | stack: none; ranks: apart | medium |
| `UT3CorewiseTangent.from_t3corewisetangent` CV:804 | `from_t3corewisetangent` cw:225 | states more: the return, spelled out | same, other ranks included: the ragged side has them | - | none |
| `UT3CorewiseCotangent.pair` CV:865 | `pair` cw:208 | `K+C` is now `S`, the tie to the masks' `C` a comment (W9) | masks of another stack: refused, by a helper that does not name the function (W9). Vector of other ranks passes (S2) | stack: none; ranks: apart | medium |
| `UniformTuckerTensorTrain.pushforward` UTTT:1668 | `pushforward` cw:243 | states more: the shapes of `v` | vector of other ranks: old `ValueError` in every mode, new a tensor (S2) | masks are apart | medium |
| `UniformTuckerTensorTrain.pushforward_boundaries` UTTT:1713 | `pushforward_boundaries` cw:293 | states more: the shapes of `v` | same (read) | - | none |
| `UniformTuckerTensorTrain.entries_corewise_tangent` UTTT:1969 | `entries_corewise_tangent` cw:322 | same; masks part apart | as `pushforward`; samples same | masks are apart | medium |
| `UniformTuckerTensorTrain.apply_corewise_tangent` UTTT:1873 | `apply_corewise_tangent` cw:351 | same; masks part apart | as `pushforward`; samples same | masks are apart | medium |
| `UniformTuckerTensorTrain.probe_corewise_tangent` UTTT:1750 | `probe_corewise_tangent` cw:386 | `'open'` allowed on the right and refused: **false in both** (W4) | as `pushforward` | masks are apart | medium |
| `UniformTuckerTensorTrain.entries_corewise_transpose` UTTT:1548 | `entries_corewise_transpose` cw:426 | same; masks part apart | same | masks are apart | none |
| `UniformTuckerTensorTrain.apply_corewise_transpose` UTTT:1469 | `apply_corewise_transpose` cw:457 | same; masks part apart | same | masks are apart | none |
| `UniformTuckerTensorTrain.probe_corewise_transpose` UTTT:1586 | `probe_corewise_transpose` cw:504 | as `probe_corewise_tangent`: false in both (W4) | same | kept from the old | medium |
| `UniformTuckerTensorTrain.entries_corewise_hessian` UTTT:2005 | `entries_corewise_hessian` cw:545 | same; masks part apart | as `pushforward`; samples same | masks are apart | medium |
| `UniformTuckerTensorTrain.apply_corewise_hessian` UTTT:1915 | `apply_corewise_hessian` cw:582 | same; masks part apart | as `pushforward`; samples same | masks are apart | medium |
| `UniformTuckerTensorTrain.probe_corewise_hessian` UTTT:1809 | `probe_corewise_hessian` cw:624 | as `probe_corewise_tangent`: false in both (W4) | as `pushforward` | masks are apart | medium |

### Geometries

| Old | New | Annotations | Checks | Reason for a weakening | Severity |
|---|---|---|---|---|---|
| `ManifoldGeometry.base_point` MF:374 | `UT3ManifoldGeometry.base_point` mf:88 | same | same; wrong slots pass (U) | masks are apart | none |
| `ManifoldGeometry.riesz` MF:394 | `UT3ManifoldGeometry.riesz` mf:100 | same | as `gauged` | masks are apart | none |
| `ManifoldGeometry.inner` MF:437 | `UT3ManifoldGeometry.inner` mf:110 | same | as `gauged` and `tangent_add` | masks are apart | medium |
| `ManifoldGeometry.norm` MF:479 | `UT3ManifoldGeometry.norm` mf:123 | same | as `gauged` | masks are apart | none |
| `ManifoldGeometry.retract` MF:525 | `UT3ManifoldGeometry.retract` mf:133 | **`minimal ranks if x` gone** (W6); the comment says more | frames differ: as `tangent_add`. **Masks of another point pass: norm 22.0 becomes 0.0 [run]** (U) | property: none; masks: apart | medium |
| `ManifoldGeometry.project_ambient` MF:588 | `UT3ManifoldGeometry.project_ambient` mf:159 | states more: the shape of the attaching matrix, was `E_left` | same: legs, sizes, stacks. `'ones'` or a vector: no longer says `squash_tails` (W14) | - | low |
| `ManifoldGeometry.transport` MF:669 | `UT3ManifoldGeometry.transport` mf:189 | same, letters renamed | same: legs; swapped masks were caught by orthonormality | - | none |
| `ManifoldGeometry.randn` MF:742 | `UT3ManifoldGeometry.randn` mf:220 | same | as `gauged` | masks are apart | none |
| `SharedManifoldGeometry.base_point` MF:891 | `UT3SharedManifoldGeometry.base_point` mf:291 | same | same: sizes, labels, masks of a group | - | none |
| `SharedManifoldGeometry.shared_frame_data` MF:914 | `UT3SharedManifoldGeometry.shared_frame_data` mf:318 | same | same, an untied point accepted by both | - | none |
| `SharedManifoldGeometry.riesz` MF:934 | `UT3SharedManifoldGeometry.riesz` mf:328 | same | same: untied, other companion, other groups, sizes. Tucker masks that differ in a group: refused, later (safe mode: as "not orthonormal") | - | none |
| `SharedManifoldGeometry.inner` MF:962 | `UT3SharedManifoldGeometry.inner` mf:341 | same | same: one line to `MANIFOLD`; a `sharing` that does not fit passes in both [run] | - | none |
| `SharedManifoldGeometry.norm` MF:979 | `UT3SharedManifoldGeometry.norm` mf:350 | same | same: one line to `MANIFOLD`; a `sharing` that does not fit passes in both [run] | - | none |
| `SharedManifoldGeometry.retract` MF:1034 | `UT3SharedManifoldGeometry.retract` mf:358 | **`minimal ranks if x` gone** (W6) | same: untied point, untied vector | none | medium |
| `SharedManifoldGeometry.project_ambient` MF:1090 | `UT3SharedManifoldGeometry.project_ambient` mf:393 | same | same: untied, other companion, other groups, sizes. Tucker masks that differ in a group: refused, later (safe mode: as "not orthonormal") (read) | - | none |
| `SharedManifoldGeometry.transport` MF:1140 | `UT3SharedManifoldGeometry.transport` mf:422 | same | same: untied, other companion, other groups, sizes. Tucker masks that differ in a group: refused, later (safe mode: as "not orthonormal") (read) | - | none |
| `SharedManifoldGeometry.randn` MF:1196 | `UT3SharedManifoldGeometry.randn` mf:455 | same | same: untied, other companion, other groups, sizes. Tucker masks that differ in a group: refused, later (safe mode: as "not orthonormal") | - | none |
| `SharedManifoldGeometry.project_tied` MF:1235 | `UT3SharedManifoldGeometry.project_tied` mf:469 | same | same: untied, other companion, other groups, sizes. Tucker masks that differ in a group: refused, later (safe mode: as "not orthonormal") (read) | - | none |
| `CorewiseGeometry.base_point` MF:1373 | `UT3CorewiseGeometry.base_point` mf:516 | **`minimal ranks if x` gone** (W6) | same | none | medium |
| `CorewiseGeometry.riesz` MF:1395 | `UT3CorewiseGeometry.riesz` mf:528 | states more: the masks | **unshared: masks of any stack pass** (W9); shared: refused | none | low |
| `CorewiseGeometry.inner` MF:1437 | `UT3CorewiseGeometry.inner` mf:552 | `K+C` is now `S` (W9) | **shared: sizes, labels and masks of the groups not checked** (W1); vector of other ranks passes (S2) | groups: none; ranks: apart | high |
| `CorewiseGeometry.norm` MF:1467 | `UT3CorewiseGeometry.norm` mf:568 | `K+C` is now `S` (W9) | **shared: sizes, labels and masks of the groups not checked** (W1); vector of other ranks passes (S2) | groups: none; ranks: apart | high |
| `CorewiseGeometry.retract` MF:1493 | `UT3CorewiseGeometry.retract` mf:583 | **`minimal ranks if x` gone** (W6) | ties, sizes, stacks same; vector of other ranks passes (S2) | property: none; ranks: apart | medium |
| `CorewiseGeometry.randn` MF:1568 | `UT3CorewiseGeometry.randn` mf:617 | same | same [run] | - | none |
| `shared` MF:1621 | `shared` mf:634 | same | same; "already shared" is no longer said | - | none |

## 7. Limits

- The comparison of signatures is by script and complete for the pairs above. The wrong calls are a selection; where a function shares its check with one that was run (`cotangent_add` with `tangent_add`, `tangent_allclose` at two frames, the shared projections with wrong masks), I did not repeat it.
- Suggested code was tried in scratch scripts, not in the library. No test suite was run.
- `minimal ranks` of the shared `retract` was not asked separately.
- `docs/` was read for the language and the conventions, not checked against the new modules.
- Scripts, in `tc/` beside this file: `enum.py` (functions, and which match), `sig.py` with `pairs.txt` (the signatures; output `sig.out`), `w1.py` and `w11.py` (wrong slots), `w2.py` to `w8.py` (wrong calls; outputs `.out`), `w9.py` and `w12.py` (truth of the properties), `w5.py`, `w10.py` and `w13.py` (what the language takes).
