# The lift to changes of the cores, its transpose, its factors, and the corewise frame: report

Tests: `tests/uniform/test_backend_corewise_lift.py` (27, with 131 subtests), about 3 s. They also pass at 39 other seeds. In the signature mode the file gives no finding that is not
on the committed list. The last section says what was revised after the check.

No wrong number was found on an ordinary input.

## Findings

**A. A negative damping is refused as a Python number and accepted as an array.** The signature allows an array of shape `()` or `C` and says `>= 0`. The check in `ufv_lift_factors` is
`isinstance(curvature_damping, (int, float))`. Since only `eps^2` enters the matrices, they come out as for `|damping|`, and `eps` comes out negative.

    ufv_lift_factors(frame, centers, shape, masks, -0.1)                      # ValueError
    ufv_lift_factors(frame, centers, shape, masks, np.array([-0.1, 0.1])).eps # [-28.8, 19.0]

The ragged `fv_lift_factors` has the same line. Not tested for arrays: whether to read the numbers of an array in a backend function is a decision.

**B. The shape of the damping is not checked, and one wrong shape passes.** It is stated only in a comment ("shape () or C"), not in a `Spec`. A point with no stack takes a damping of shape
`(1,)` and returns `eps` of shape `(1,)`, where the stack is `()`. Shapes `(2, 1)` and `(3,)` at `C = (2,)` are refused, by `damped_pseudo_inverse` and by numpy's broadcasting.

**C. The docstring of `ufv_tied_lift_factors` states a restriction that the function does not have.** "The frame's boundary legs must have size 1, as for the ragged twin." The uniform
signature does not say so, the code does not check it, and the mathematics does not need it: the tests of tied factors have legs of ranks 2 and 3 and pass. The ragged `fv_tied_lift_factors` does
refuse such legs, as a stated limitation, which looks removable for the same reason (not tried).

**D. `utv_corewise_lift_transpose` does not check the width of the left masks against its other arguments.** The covector and the factors have the one width `max(rL, rR)`.

- `rL > rR`, left masks one slot too narrow: refused, but by `ut3_apply_masks`, which names itself. So the test of misfits for this function asks for a `ValueError` only.
- `rL < rR`: accepted, and the result has the width of the masks. No other argument says what `rL` is, so nothing here can be compared with; a caller has to know.

**E. `ufv_lift_factors` names itself in the refusal of a negative damping when called for `ufv_tied_lift_factors`**, although it is given `who=`. The message writes the name out.

**F. Docstrings that describe a uniform function by the ragged one or by bits.** `utv_corewise_lift`: "Per stack element, the real block is the ragged lift of the real blocks".
`ufv_tied_lift_factors`: the per-mode fields are "bit for bit" those of `ufv_lift_factors`. `ufv_lift_factors`: the padded singular values are "exactly 0", which the checker found
is not always so (the clip removes them, and the result is right). `ut3_corewise_frame` is "the twin of" and does not say what it is for: at this frame a change of the
cores is a tangent vector, whose tensor is the derivative.

## Something to know: a filter that must be zero in the padding

`tied_filters` has a level for each stored singular value of the group, and the levels that are not real must be 0. The lift adds up all levels and takes no mask for them, and the companion's
vectors there can be anything. So this zero is part of what `LiftFactors` is (its docstring says so), and `test_filters` asserts it. It is the only thing asserted about a slot that is not real.

## Results that stand in the tests

- **The lift is exact without damping**, for coordinates that are not gauged and ranks that are not minimal (`assert_lifts`). The library's docstrings state it. The argument: with
  `Hc[i] = U[i] S[i]`, changing `D[i]` by `dB` gives `U[i]` over `S[i] dB`, so `S[i] dB = V[i]` is wanted, and `S[i]^+ V[i]` solves it when `S[i]` has full row rank. With `Hc[i] = L[i] T[i]` for
  every `i < d-1`, the rest of the chain after core `i` is `T[i] R[i+1] ... R[d-1]`, so `dG T[i] = H[i]` is wanted, and `H[i] T[i]^+` solves it when `T[i]` has full column rank. The frame of a T3
  with random cores has both: its up and right ranks are those of the tensor at these edges.
- **The tied lift is exact** for `V[i] = S[i] E` in the group: `M_g dB = M_g E` is then solvable, and `M_g^+` gives a solution.
- **The singular values** of `S[i]`, `T[i]` and `M_g` are those of the tensor at the mode, at the bond, and at the modes of the group side by side. The frame is orthonormal.

## What the older tests check that these do not

| Older check | Why not here |
|---|---|
| agreement with the ragged functions, element by element | the uniform layer is defined on its own |
| the same bits with clean and with dirty padding, in the frame, the coordinates and the companion | bits. Every input here has junk in its padding, and the expected values do not |
| `test_the_clip_is_at_the_real_dimensions`, `test_the_group_clip_is_at_the_real_dimensions`: a singular value at about 8e-16 (single) or 1.8e-15 (group) of the largest is kept, because the default clip is taken at the real sizes and not at the padded ones | it asserts what happens to a number at the level of rounding. **You may see this differently:** the docstring does promise it, and with a clip at the padded sizes the storage width would decide between about 1e15 and 0. No test here notices that change |
| the zero-padded restart | covered in another form: `test_a_point_of_lower_rank_than_its_cores`, a tensor of rank one and the zero tensor in cores with more slots; and `test_small_singular_values_are_kept`, values of 1e-4 next to the largest |
| `_uniform_lift_sigma_min` | a function of `geometry.py`, not of this family |
| `shared_data` is the very object given | identity of objects; that it is there is shown by `test_lift` |
| the per-mode fields of the tied factors equal the untied ones | bits; `test_lift` checks what they do at a mode alone and at the TT cores |
| `K` with two axes for the tied adjoint, dampings 0 and 10 | `K` with two axes is in the untied cases; the damping is part of the filter and does not take another path |

Added after reading them: nothing. The point with a bond of rank 0 in one stack element was added at the same time, from the guidance page.

## The fault script

| Function | unchanged | forget masks | ignore:rcond | ignore:who | nudge | junk |
|---|---|---|---|---|---|---|
| `utv_corewise_lift` | green | red, seen | | | green, ok | nothing to change |
| `utv_corewise_lift_transpose` | green | red, seen | | | green, ok | nothing to change |
| `ufv_lift_factors` | green | red, seen | red, seen | green, **not seen** | green, ok | nothing to change |
| `ufv_tied_lift_factors` | green | red, seen | red, seen | | green, ok | nothing to change |
| `ut3_corewise_frame` | green | | | | nothing to change | nothing to change |
| `ut3_corewise_frame_masks` | green | red, seen | | | nothing to change | nothing to change |

`ignore:who` is only the name in an error message. The caller has checked the same arguments before it calls, so no input reaches a message where it shows (and see E). No test wanted.

The table is that of the revised file; the first version gave the same. For the first version I also planted 15 faults by hand in a copy of the library
(unmasked inputs, a group's sum left out, the identity on the right leg reversed, a damping that is not relative, a filter not zeroed, no default clip, and others). All were red.

## The guidance page, the brief and the reference module

- The reference module has no point with gaps in its masks. `random_point` here is close to the one in `test_shared_retract_project_transport.py`: the point of a random T3, its slots put in another
  order, junk in the padding. A third family that needs it would be a reason to move it there.
- The brief lists the reference module twice, the second time for functions of the core space. Both applied.
- I ran the fault script and a second test process at the same time for about two minutes. The brief asks for one at a time.

## After the check

`corewise_lift_check.md` planted 31 faults: 26 before reading the tests and 5 after. The first version did not see 6 of them, and saw one by luck. The revised file sees all 31, at each of
the three seeds tried.

| Remark | What changed |
|---|---|
| `last_leg_left_mask`, I1 | the point with two axes of `C` has `rL = rR` |
| `one_mode_width`, I2 | the point with one mode has `rL > rR` |
| `svals_clipped_by_rcond` | `test_singular_values` gives `rcond=0.9`, which must not touch them |
| `group_levels_of_one_mode`, I4 | the pair of tied modes has given ranks, so that in one stack element the first mode has fewer levels than its group; `test_filters` asserts it |
| `late_two_axis_tied_filter` | the tied case with two groups has `C = (2, 3)` and `K = (2,)` |
| `late_default_clip_far_too_high` | new: `test_small_singular_values_are_kept`, for the factors and for the filter of a group |
| `late_tied_default_clip_far_too_low`, I3 | `low_rank_point` is made of products of random vectors. For a group, rounding is then 1e-20 to 2e-17 of the largest value (400 seeds), and the test asserts that it is not zero. For a single `S[i]` or `T[i]` it is still mostly far smaller than that; a low clip there is seen by `test_definition` |
| N1 | the test of an input is gone: two lines in `UtvCorewiseLift.test_definition` |
| S3 | the negative damping has a test of its own, for each of the two functions |
| P1, P2 | the argument stands in the docstrings of the two tests |

The vectors of `low_rank_point` are positive for a reason. With normal ones the tensor can be small next to the products of its cores, and rounding next to its largest singular value is then
larger: in 400 seeds it was above the default clip for about 1 group in 100, and up to 100 times it. There the undamped lift inverts rounding. This is what a clip relative to the largest value
does, not an error in the code, but it is a limit of "a zero-padded warm start gives finite factors at `eps = 0`": finite, and possibly very large.

Not taken:

- **S1, S2, S4.** Each is one statement about one result, and the failing line says which part broke.
- **C1**, the filter is 0 past the real levels: kept, as the checker advises, for the reason given above.
- **P3, P4.** That the singular values are the tensor's is stated in "Results that stand in the tests" and in the docstrings of the tests.
- **T1**, `test_lift`: kept, as advised. It is the only test of the per-mode matrices of the tied factors.
- **H1 to H3**, the long helpers. `random_point` is what gives gaps and four widths, and belongs in the reference module if another family needs it. `companion` and `lift_factors` keep the
  tests of the lift apart from those of the factors, and put junk where the library puts zeros. I found no shorter form that does both.
- The checker's remark that the padded singular values are not always exactly 0, against the docstring of `ufv_lift_factors`, is one for the library: I add it to finding F.
