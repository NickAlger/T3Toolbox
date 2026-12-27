# Audit: `match_types` and `check_numerical_properties` in `uniform/tucker_tensor_train.py` and `UT3Masks`

Short names: **U** = `t3toolbox/uniform/tucker_tensor_train.py`, **M** = `t3toolbox/uniform_tucker_tensor_train.py`. Commit dc3fade99. The repository was not changed.

"Run" = I ran it. "Read" = concluded from the code. Proposed checks were tried in a scratch copy of the library, not in the repository.

## In short

- 83 functions and methods, enumerated by script: 67 in U, 16 of `UT3Masks` in M. (`__rmul__`, `__add__`, `__radd__`, `__sub__`, `__rsub__` are aliases and not counted.)
- 28 call `match_types` as the first statement, all in U. 55 do not: **13 are gaps**, 42 have nothing to check once the object is valid.
- The largest gap is not a method: **`UT3Masks` never checks itself**. Every sibling that holds arrays has a `validate`; neither masks class does.
- The functions of `(x, masks)` are in good order. Ragged for uniform, bundled for separate, masks of another width, stack, `d` or class, a tuple, swapped arguments: all refused with a clear message (run). Three sampling functions and `corewise_equal` are the exceptions.
- **No numerical precondition is missing.** The only two functions that have one, `t3svd` and `rank_adjustment_sweep`, state it and check it (run: junk, gaps, varying ranks, legs wider than 1, `masks=None`).
- The properties on returns fall short of the old class: `minimal ranks` in 6 signatures, orthogonality in 7.

## 1. No error, and a wrong or meaningless result

### 1.1 `UT3Masks(...)` accepts anything (M:424). High

| Call (run) | Today |
|---|---|
| `UT3Masks(np.array([2,3,2]), np.array([1,3,2,1]))`, ranks where masks are due | an object |
| integer or float arrays; `0.5*mask` | an object; `tucker_ranks` is `[1., 1.5, 1.]` for the last |
| `d` rows of TT mask, not `d+1`; two different stacks; the two masks swapped | an object, with `tt_ranks` of the wrong length |
| `UT3Masks(None, None)` | an object holding `array(None, dtype=object)` |

A bad object is refused later, by the first function that matches it, under that function's name. `narrowed`, `tucker_ranks`, `tt_ranks`, `n`, `r` and `==` never notice.

Change: after the read-only copies in `__post_init__`, call a `validate` like the siblings':

    def validate(self) -> None:
        match_types(UT3Masks.validate, locals(), who='UT3Masks')

Tried: every case above is then refused, with both masks named. Jax booleans and lists still work, since the copy comes first. Construction goes from 3 to 14 microseconds. On ten test files (`test_ut3`, `test_ut3_manifold`, `test_uniform_tucker_tensor_train`, `_direct_sum`, `_weighted`, `_chain_functions`, `test_properties_of_uniform_returns`, `test_boundary_arguments_ut3`, `test_genuine_end_cores`, `backend/test_geometry`) one test fails: `test_validate_raises_on_nonbool_mask`, which builds a float mask and expects the T3 to refuse it. The refusal now comes one step earlier, so the test moves.

A traced mask gives numpy's raw `TracerArrayConversionError` (M:428). `common.require_concrete_masks` has a good message for this and could be called before the copy. Letting jax trace the masks is planned, so this may not be worth doing now.

### 1.2 `UT3Supercores.concatenate` and `.stack` accept the old bundled class and drop its masks (U:253, U:309). High

Run: `ut3.UT3Supercores.concatenate([old, old])`, with `old` a `UniformTuckerTensorTrain`, returns a `UT3Supercores`, and so does `stack((old, old))`, and a mixture of the two classes. The masks are gone without a word. This matters while the two classes live side by side.

Other wrong pieces fail deep down:

| Call (run) | Today |
|---|---|
| `concatenate` of masks, ragged T3s, `(x, masks)` pairs or `None` | `AttributeError: ... no attribute 'N'` |
| `concatenate(x)`, no list | `'UT3Supercores' object is not iterable` |
| `stack(())` | `IndexError: tuple index out of range` |
| `stack((x, stacked_x))` | numpy's "inhomogeneous shape" |

Change: check the class of each piece, as `_AtFrame._of_this_class` does in `tangent_vectors.py:270`, then match each piece under its place, as the ragged `stack` does (`match_types('...stack', **{'tree[0]': (value, class_pattern(UT3Supercores))})`). Tried for `stack`: it refuses other widths and shapes and names the piece, so the hand-written layout check can go. For `concatenate` the pieces have different `d`, which a pattern cannot rename (`SyntaxError`, tried); match them one at a time, as `ut3_concatenate` does.

### 1.3 `corewise_equal` does not match (U:544). High

| Call (run) | Today |
|---|---|
| `corewise_equal(old, old, m, m)`, bundled objects | `True` |
| `corewise_equal(xs, xs, m, m)`, `xs` stacked, `m` without a stack | `True`: the masks are spread over the stack |
| `corewise_equal(x, y, m, frame_masks)` | `False`, as if compared |
| both masks a frame's, or of another width or `d` | an error that names `ut3_apply_masks` |
| ragged, `None`, swapped arguments, tuples | `AttributeError` |

The annotations are already right: `y` has letters of its own (`dy`, `Cy`, `Ny`), so two T3s of different sizes fit. Change: `match_types(corewise_equal, locals())` first. Tried: honest mismatches of shape, `d`, stack or width still return `False`, and all the cases above are refused. The docstring's "never an error" then needs to say that it is about two valid T3s.

### 1.4 Numbers that are silently changed. Medium

| Call (run) | Today | Where |
|---|---|---|
| `x.narrowed(n=2.7)`, `x.narrowed(n='2')` | width 2. The masks' method raises on the same `2.7` | `_narrower`, U:324 |
| `ut3.randn(S, (2.7, 2, 2), 2)`, also `zeros` | ranks 2, 2, 2 | backend `_broadcast_ranks` |
| `ut3.randn(S, -1, 2)`, also `zeros` | Tucker ranks 0: the zero tensor | same |
| `ut3.t3svd(x, m, max_tt_ranks=-3)` | bond ranks 0, norm 0.0. Ragged clamps in the same way | backend `_cap_ranks` |
| `xs.direct_sum_stack(0.0)`; `axis=(0, 0)` | accepted; a repeated axis counts once | backend `_stack_axes` |

`match_types` does not catch these: `Optional[int]` alone states no pattern, and `len='d'` reads only a length. The first is fixed by removing `int(...)`. The others belong in the backend functions named; the last two may be intended.

## 2. Preconditions and signatures

- **Numerical preconditions: complete.** Run on `t3svd(assume_orthogonal=True)`, `t3svd(sharing=)` and `rank_adjustment_sweep(sharing=)`: correct inputs with junk, gaps, varying ranks and wide legs pass, and the same arrays with `masks=None` are refused. No other function needs one, and I propose none.
- **`probe` states a type it refuses (U:975).** `incoming_right` allows `'open'`, and `_require_right_leg_closed` (U:1000) then raises. Change: leave `'open'` out of that `Literal` and give the sentence in `notes=`. Tried on a small function: `match_types` refuses `'open'` and adds the note. The hand check can then go.
- **`unscale_modes` states only the class (U:172).** The old method writes out the shapes. Section 3 has the change.

## 3. Poor messages

| Where | Call (run) | Today | Change |
|---|---|---|---|
| `entries` U:914, `apply` U:954, `probe` U:999 | `x` ragged, `None` or masks | `AttributeError: 'TuckerTensorTrain' object has no attribute 'N'` | `match_types` is the first statement, but its `notes=_sample_notes(x.shape, x.N, ...)` is computed before it. Let `_sample_notes` take the object and return no notes if it is of another class |
| `__truediv__` U:159 | `x / y`, `xs / [1., 2.]`, `x / 'a'` | `unsupported operand type(s) for /: 'float' and ...` | `match_types` first (tried) |
| `__mul__` U:146 | `x * 'a'` | names `ut3_scale`; the other cases are clear, by hand | `match_types` with the present sentence as a note (tried; a wrong stack becomes a `ValueError`) |
| `zeros`, `ones`, `randn` U:383, 393, 405 | `stack_shape=3` or `None` | `'int' object is not iterable`, from `tuple(stack_shape)` | `match_types` first, as the old class does (tried) |
| the same | wrong rank count, an integer for `shape` | clear, but names `ut3_zeros` or `ut3_corewise_randn` | the same call |
| `unscale_modes` U:176 | a list, an array, another width or shape | clear, by `_require_packed` | write out the types; `match_types(..., notes=_sample_notes(...))`. Tried: equally clear. For another width it shows both widths but loses the repacking advice: `_sample_notes(x.shape, x.N, (), scales=scales)` gives that only when I read it, and my run cut the message at three lines |
| `UT3Masks.direct_sum` M:479 | supercores, `None`, a tuple | `'UT3Supercores' object has no attribute 'data'` | `match_types` first (tried) |
| the same | a frame's masks, a bundled T3 | "got a tuple of 4", names `ut3_direct_sum_masks` and `masks_y` | the same call |
| `UT3Masks.concatenate` M:515, `.stack` M:561 | supercores, `None`, `()`, other widths or `d` | `AttributeError`, `IndexError`, numpy's "inhomogeneous shape", `__init__() takes 3 positional arguments but 5 were given` | class check, then one match per piece. `stack` also needs one `n` and `r`: a check in `ut3_stack_masks` |
| `segment`, `widened`, both classes | a float | "slice indices must be integers", "`pad_width` must be of integral type" | low; a check in `_segment_sites` and `_wider` |
| `to_dense`, `norm`, `squash_tails` | a closing vector of another width | clear, but names no function | low; `_require_leg_width` could take `who` |

Smaller: messages say `norm:`, `sum:`, `apply:` from `match_types` and `ut3.inner:`, `ut3.probe:` from the hand-written ones. One form would read better.

## 4. Properties the signatures leave out

Checked with a script of my own (numpy on the slots in use, none of the library's checkers): 400 random T3s with `d` = 1, 2, 4, gaps, junk of size 1000, stacks `()`, `(2,)`, `(2,1)` with varying ranks, legs up to 3.

| Function | Add | Held |
|---|---|---|
| `down_`, `up_`, `left_`, `right_orthogonalize_*` U:636-721 | on the masks: `minimal ranks(N[i]) if masks`. Backend and old class state it | 226 of 226 each |
| `ones` U:387 | on the masks: `minimal ranks(N[i])` | 400 of 400 |
| `from_t3` U:351 | on the masks: `minimal ranks(N[i]) if x` | 79 of 79 |
| `apply_masks` U:431 | `orthogonal(tt[0]) if x, orthogonal(tt[d-1]) if x` | 400 of 400 each |
| `__mul__`, `__truediv__`, `__neg__` | `orthogonal(tt[d-1]) if self` | 400 of 400 each |
| `widened`, `narrowed` | `orthogonal(tt[0]) if self, orthogonal(tt[d-1]) if self` | 400 of 400 each |
| `segment` | `orthogonal(tt[0]) if self`; comment "left-orthogonal if self is", as the old class | 2400 of 2400 each |
| `reverse` | comment: "left-orthogonal if self is right-orthogonal, and conversely" | 400 of 400 each |
| `rank_adjustment_sweep` U:820 | comment, now empty: "`mq[0] = mr[0]`, `mq[d] = mr[d]`; right-orthogonal after `'right_to_left'` if the Tucker cores of `x` are orthonormal, left-orthogonal after the other" | 800 of 800 |
| `squash_tails` | comment: squashed if both ends are closed. The language has no "and" | 400 of 400 |

False, so not proposed: `minimal ranks` after `squash_tails` (132 of 226); `orthogonal(tt[0]) if self` for `__mul__` (100 of 400); orthogonality after a left or right sweep of any `x` (0 of 400 for the left one). For a truncated `t3svd`, my caps did not break minimality, but the old class's docstring has an example that does.

Three obstacles:

1. **`from_t3` cannot state it with class names alone.** `minimal ranks(N[i])` needs a `value='(N[0],...,N[d-1])'` written in the signature, and the one inside a class is not seen: `SyntaxError` (run). Writing out the letters of the returned `UT3Supercores` is accepted (run).
2. **The test mode misreads `if x` when `x` is a `UT3Supercores`.** `tests/_comment_test_mode.py` takes "has a `.data`" as the sign of an object, and this class has none. So the condition counts as met, and the true claims on `apply_masks` and `__mul__` were reported as false (run). It must be taught this first.
3. **For methods of the supercores alone, `real=` names masks that are not in the call.** The property is true for any masks, but nothing can check it. State it, as the old class and `ut3_scale` do, or make it a comment. The sibling `UT3FrameSupercores.reverse` puts it in the docstring.

Also found, and used by no function here: a structural property on an **argument** is not checked when `masks` is `None`, though `None` means every slot is in use; and `squashed` stated on a `UT3Supercores` argument raises `IndexError` (both run).

## 5. Annotations and logic in the frontend

- `supercores` (U:75) lacks `real=`, `uniform_structure` (U:108) lacks `Spec(value='C')` for the stack; the old class has both. Low.
- `inner` and `allclose`: that `'open'` needs the same slots in both is in the docstring and not beside the argument, where the old class has it. Low.
- Five private helpers have no annotations: `_narrower`, `_map_leaves`, `_to_meet`, `_orthogonalized`, `_is_orthogonal`. `_refuse_sum` lacks `other: object`.
- **`narrowed` is written twice by hand** (U:301 with `_narrower`, M:548), while the backend's `ut3_narrowed` takes cores and masks together. `widened` is already split into `ut3_widened` and `ut3_widened_masks`; the same split removes both.
- **`concatenate` finds the common widths and widens in the frontend**, in both classes. For frames `ufv_concatenate` does it (read).
- `stack`'s layout check belongs in `ut3_stack`, whose docstring leaves it to the caller.
- `allclose` (U:535-541) and `data_size` (U:586-588) hold logic that a user of raw arrays cannot call. Frames have `ufv_supercores_allclose`.
- The frontend calls private backend functions: `_widen_modes`, `_masked_to_meet`, `_ut3_difference_norm`, `_supercore_real_slots`.

## 6. Every function

*same* in the first column: the backend function called makes the same match, so a call here would add only a better name. "none" in the numerical column: nothing numerical is needed. "ok": nothing to add.

### `UT3Supercores` (U)

| Line | Method | `match_types` | Numerical | Annotations missing | Properties to add | Checks by hand | Severity |
|---|---|---|---|---|---|---|---|
| 61 | `validate` | yes | none | ok | | | |
| 65 | `__post_init__` | through `validate` | none | ok | | | |
| 69 | `__repr__` | nothing to check | none | ok | | | |
| 75 | `supercores` | nothing to check | none | `real=` | | | low |
| 83 | `d` | nothing to check | none | ok | | | |
| 88 | `N` | nothing to check | none | ok | | | |
| 93 | `n` | nothing to check | none | ok | | | |
| 98 | `r` | nothing to check | none | ok | | | |
| 103 | `stack_shape` | nothing to check | none | ok | | | |
| 108 | `uniform_structure` | nothing to check | none | `value='C'` | | | low |
| 113 | `size` | nothing to check | none | ok | | | |
| 119 | `contains_jax` | nothing to check | none | ok | | | |
| 122 | `to_jax` | nothing to check | none | ok | | | |
| 125 | `to_numpy` | nothing to check | none | ok | | | |
| 128 | `copy` | nothing to check | none | ok | | | |
| 132 | `__mul__` | **no**, same | none | ok | section 4 | `raise`, replaceable | low |
| 154 | `__truediv__` | **no** | none | ok | section 4 | | medium |
| 161 | `__neg__` | nothing to check | none | ok | section 4 | | low |
| 164 | `_refuse_sum` | nothing to check | none | `other: object` | | `raise`, right as it is | |
| 170 | `unscale_modes` | **no** | none | the shapes of `scales` | | `_require_packed`, replaceable | medium |
| 180 | `direct_sum` | yes, same but for `shape` | none | ok | | | |
| 204 | `direct_sum_stack` | nothing but `self`, same | none | ok | | | |
| 217 | `reverse` | nothing but `self`, same | none | ok | comment | | low |
| 226 | `segment` | nothing but `self`, same | none | ok | section 4 | | low |
| 253 | `concatenate` | **no** | none | the language has no sequence of objects | | | **high** (1.2) |
| 264 | `widened` | nothing but `self`, same | none | ok | section 4 | | low |
| 277 | `narrowed` | nothing but `self` | none | ok | section 4 | `_narrower` | medium (1.4) |
| 304 | `unstack` | nothing but `self`, same | none | return in a comment, right | | | |
| 309 | `stack` | **no** | none | tree in a comment, right | | layout `raise`, replaceable | **high** (1.2) |

### Module functions (U)

| Line | Function | `match_types` | Numerical | Annotations missing | Properties to add | Checks by hand | Severity |
|---|---|---|---|---|---|---|---|
| 322 | `_narrower` | private | none | all | | `raise`: to the backend | medium (1.4) |
| 330 | `_map_leaves` | private | none | all | | | |
| 335 | `_given` | private | none | ok | | | |
| 343 | `_masked` | private | none | names and `real=` of the return | | | low |
| 351 | `from_t3` | yes | none | ok | `minimal ranks(N[i]) if x` | | low |
| 366 | `to_t3` | yes, same | none | return in a comment, right | | | |
| 375 | `zeros` | **no**, same | none | ok | | | low |
| 387 | `ones` | **no**, same | none | ok | `minimal ranks(N[i])` | | low |
| 397 | `randn` | **no**, same | none | ok | | | low |
| 409 | `save` | yes, same | none | ok | | | |
| 419 | `load` | nothing to check | none | ok | | | |
| 431 | `apply_masks` | yes, same | none | ok | both orthogonal forms `if x` | | low |
| 440 | `to_dense` | yes | none | ok | | | |
| 453 | `norm` | yes | none | ok | | | |
| 469 | `inner` | yes | none | comment for `'open'` | | same slots: in the backend, right | low |
| 502 | `_to_meet` | private | none | all | | | |
| 508 | `allclose` | yes | none | comment for `'open'` | | the same | low |
| 544 | `corewise_equal` | **no** | none | ok | | | **high** (1.3) |
| 571 | `sum` | yes | none | ok | | | |
| 580 | `data_size` | yes, the only match | none | ok | | | |
| 594 | `squash_tails` | yes | none | ok | comment | | low |
| 631 | `_orthogonalized` | private | none | all | | | |
| 636 | `down_orthogonalize_tucker_cores` | yes, same | none | ok | `minimal ranks(N[i]) if masks` | | low |
| 658 | `up_orthogonalize_tt_cores` | yes, same | none | ok | the same | | low |
| 680 | `left_orthogonalize_tt_cores` | yes, same | none | ok | the same | | low |
| 702 | `right_orthogonalize_tt_cores` | yes, same | none | ok | the same | | low |
| 724 | `is_left_orthogonal` | yes, same | none | ok | | | |
| 734 | `is_right_orthogonal` | yes, same | none | ok | | | |
| 744 | `_is_orthogonal` | private | none | all | | | |
| 749 | `t3svd` | yes, same | **yes**, complete | ok | | | |
| 801 | `rank_adjustment_sweep` | yes, same | **yes**, complete | comment on the new ranks | comment | | low |
| 829 | `has_shared_tucker_factors` | yes | none | ok | | | |
| 844 | `minimal_ranks` | yes | none | ok | | | |
| 858 | `has_minimal_ranks` | yes | none | ok | | | |
| 869 | `oversampled_ranks` | yes | none | ok | | `p` in the backend, clear | |
| 887 | `entries` | yes, but `x` is read before it | none | ok | | | medium |
| 921 | `apply` | yes, but `x` is read before it | none | ok | | | medium |
| 961 | `probe` | yes, but `x` is read before it | none | **`'open'` is allowed on the right and refused** | | `_require_right_leg_closed`, replaceable | medium |

### `UT3Masks` (M)

| Line | Method | `match_types` | Numerical | Annotations missing | Properties to add | Checks by hand | Severity |
|---|---|---|---|---|---|---|---|
| 424 | `__post_init__` | **no**, and no `validate` | none | ok | | | **high** (1.1) |
| 433 | `data` | nothing to check | none | ok | | | |
| 441 | `tucker_ranks` | nothing once valid | none | ok | | | |
| 446 | `tt_ranks` | nothing once valid | none | ok | | | |
| 451 | `n` | nothing once valid | none | ok | | | |
| 456 | `r` | nothing once valid | none | ok | | | |
| 461 | `stack_shape` | nothing once valid | none | ok | | | |
| 466 | `direct_sum` | **no**, same but for the class | none | ok | | | medium |
| 481 | `direct_sum_stack` | nothing but `self`, same | none | ok | | | |
| 492 | `reverse` | nothing but `self`, same | none | ok | ok | | |
| 501 | `segment` | nothing but `self`, same | none | ok | ok | | |
| 515 | `concatenate` | **no** | none | the language has no sequence of objects | | | medium |
| 524 | `widened` | nothing but `self`, same | none | ok | ok | | |
| 537 | `narrowed` | nothing once valid | none | ok | ok | two `raise`: to the backend | low |
| 556 | `unstack` | nothing but `self`, same | none | return in a comment, right | | | |
| 561 | `stack` | **no** | none | tree in a comment, right | | | medium |

"Nothing but `self`": the object was checked when it was made and the other arguments are plain integers, which the matcher does not read. The old class calls `match_types` in `widened` and `narrowed` all the same; it would check nothing new.

## 7. The sibling modules: the same kinds of gaps

| Kind | Where | |
|---|---|---|
| masks class without a check | `UT3FrameMasks` (integers accepted) | run |
| bundled class accepted, masks dropped | `UT3FrameSupercores.concatenate`, `.stack` | run |
| the same | `UT3CorewiseTangentSupercores.zeros`, `UT3CorewiseCotangentSupercores.zeros` | run |
| public, no `match_types`, arguments of a type | `_CorewiseCoordinates`: `zeros`, `+`, `-`, `*`, `/`; `_Coordinates`: `zeros`, `*`, `/`; `stack_tangents` | read |
| no `match_types`, a sequence or a tree | `concatenate` and `stack` of `_AtFrame` | read |
| the object is read before the match, by `_sample_notes` | the 9 sampling functions of `corewise_vectors.py` and the 6 of `tangent_sampling.py` | read; run for `tangent_entries` |
| delegates in one line, so the message names another function | `inner` and `norm` of the shared manifold and the corewise geometry | read |
| private helpers without annotations | all four modules | read |

No sibling was found to state a numerical precondition and leave it unchecked. The shared geometry's `inner` and `norm` have no check of their own, and pass the call to `MANIFOLD`, which has. I looked at this by a search and not function by function.

## 8. A possible order

1. `validate` for `UT3Masks`, and with it `UT3FrameMasks`.
2. `corewise_equal`; `UT3Masks.direct_sum`; `zeros`, `ones`, `randn`; `/`, `*`; `unscale_modes`: one line each.
3. `concatenate` and `stack` of all the classes, with one shared class check.
4. `_sample_notes`, which repairs 18 functions at once, and `probe`'s `'open'`.
5. `narrowed` and the widening in `concatenate` to the backend.
6. The properties, after the test mode is taught about `UT3Supercores`.

## 9. Limits of this audit

- The changes marked "tried" passed `test_ut3`, `test_ut3_manifold` and the other files in 1.1, but for the one test named. The full suite, the doctests and the signature lints were not run.
- With the check, `x * 2.0` takes 55 microseconds and not 45. One cached match costs about 20.
- Scripts beside this file: `list_functions.py` (the list), `wrong.py` to `wrong4.py` and `last.py` (the wrong calls), `verify.py` (properties), `num.py` (numerical checks), `lang.py` (what the language accepts), `patch.py`, `patch2.py`, `again.py` (the trial changes; the scratch copies they need were deleted).
