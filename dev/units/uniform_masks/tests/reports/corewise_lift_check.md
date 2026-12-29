# Check of the tests of the lift: `utv_corewise_lift`, its transpose, the lift factors, `ut3_corewise_frame`

Tests: `tests/uniform/test_backend_corewise_lift.py` (backend, 24 tests; there is no frontend file). All pass in under 3 s, also at 12 other seeds.

**In short.** 26 faults were planted before the test file was opened. 23 are seen and 3 are not: the last bond read through the left mask when `rL = rR`, one mode
with `rL > rR`, and singular values cut by `rcond`. One of the 23 is seen by the luck of the draw (2 of 5 seeds). Five more were planted after the reading, to try
remarks made there, and 3 of those are not seen. No function was found to compute a wrong number; three remarks on what the functions say or accept are at the end.

## 1. The faults

Each is one edit in its own copy of the package, `scratch/q16_check/<name>/t3toolbox`. The edits are in `make_faults.py` and `make_late_faults.py` there. Each was
checked to change a result (real slots only) or a refusal on a valid input with `witness.py`, which compares with the unedited package. `utv`, `ufv`, `conv` are
`utv_operations.py`, `ufv_operations.py`, `ufv_conversions.py`. Each of the 26 was also run at seeds 1 to 4.

| Name | What | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `lift_KC_swapped` | `K` and `C` swapped in the Tucker part when they have one shape | `utv`, lift | none exists | yes: the case `the left chain is wider` (see the note) |
| `lift_left_leg_padded_in_front` | `dG` widened to `max(rL, rR)` on the wrong side of the left leg | `utv`, lift | | yes |
| `last_leg_left_mask` | the last bond of the cores has the left mask, not the right one, if `rL = rR` | `utv`, `_point_masks_at` | | **no** |
| `tie_two_modes_only` | the third mode of a group is not tied | `utv`, `_tie_group_slices` | | yes |
| `first_group_only` | only the first group is tied | `utv`, `_tied_lift_groups` | | yes: `test_tied`, `test_tied_least_squares` |
| `group_sum_two_modes` | the transpose sums two modes of a group of three | `utv`, `_group_sum` | | yes: `test_adjoint_of_the_tied_lift` |
| `transpose_right_leg_cut_to_rL` | the transpose loses the last core's right slots past `rL` | `utv`, transpose | | yes |
| `boundary_prefix_mask` | the identity at the right leg stands at the first slots, not the real ones | `ufv`, lift factors | | yes |
| `boundary_first_element` | that identity is the first stack element's for all | `ufv`, lift factors | | yes |
| `boundary_damped` | that identity is damped like the other bonds | `ufv`, lift factors | | yes |
| `one_mode_width` | with one mode `bond_pinvs` has width `rR`, not `max(rL, rR)` | `ufv`, lift factors | | **no** |
| `norm_of_whole_stack` | `eps` from the largest norm of the stack | `ufv`, lift factors | | yes |
| `norm_two_axis_stack` | `eps` from a norm over the last axis of `C`, if `C` has two | `ufv`, lift factors | | yes: `test_definition` |
| `damping_first_element` | a damping for each element: the first is used for all | `ufv`, lift factors | | yes |
| `negative_damping_accepted` | the check is dropped | `ufv`, lift factors | | yes |
| `bonds_from_unmasked_centers` | `T[i]` from centers that are not masked | `ufv`, lift factors | | yes |
| `tucker_from_unmasked_centers` | `S[i]` from centers that are not masked | `ufv`, lift factors | | yes |
| `rcond_not_for_bonds` | a given `rcond` is used for `S[i]` only | `ufv`, lift factors | | yes: `test_rcond` |
| `no_default_clip` | `rcond=None` clips nothing | `ufv`, `_real_rcond` | | yes |
| `svals_clipped_by_rcond` | singular values under `rcond` are returned as zero | `ufv`, lift factors | | **no** |
| `group_levels_of_one_mode` | the levels of a group counted from its first mode | `ufv`, `_real_group_levels` | | yes, but by luck: at seeds 0 and 1, not at 2, 3, 4 |
| `tied_damping_absolute` | the group's filter has the damping without the norm | `ufv`, tied factors | | yes |
| `tied_rcond_ignored` | a given `rcond` does not reach the group's filter | `ufv`, tied factors | | yes: `test_rcond` |
| `tied_filter_first_element` | the tied solve uses the first stack element's filter | `sharing`, `_tied_filtered_solve` | | yes |
| `corewise_up_mask_all_true` | the up mask of the corewise frame is all true | `conv` | | yes |
| `corewise_masks_prefix` | the masks have the ranks right and the slots wrong | `conv` | | yes |

Note on `lift_KC_swapped`: a plain swap fails on shapes that differ, so the edit swaps only where the stack begins with the axes of `C`. The tests see it at `K = (2, 3)`,
`C = (2,)`.

**Not seen.** In the lines below `t` is the test module, `ref` the reference module and `rng = np.random.default_rng(0)`. The script is `unseen.py`.

`last_leg_left_mask`. No point of the tests has `rL = rR`, except the low-rank one, which does not reach the lift. The library's own frames always have it.

    p, m = t.random_point(rng, extra=(1, 0, 3, 3));  v = ref.random_tangent(rng, p.frame, m)          # rL = rR = 8
    dB, dG = utv_corewise_lift(v.coordinates, ufv_lift_factors(p.frame.supercores, p.centers, p.shape, m.data, 0.0), p.shape, m.data)
    # real slots of the right leg: 5, 6, 7.  dG[-1] is not zero at: 5, 6 with the fault; 5, 6, 7 is right
    # |derivative along (dB, dG) - tensor of v| / |tensor of v|:  0.26 with the fault; 3e-16 is right

`one_mode_width`. The case `one mode` has `rL = 6`, `rR = 8`. The other order is tried with three modes only.

    p, m = t.random_point(rng, shape=(5,), tucker_ranks=3, extra=(0, 1, 3, 1));  v = ref.random_tangent(rng, p.frame, m)          # rL = 8, rR = 6
    utv_corewise_lift(v.coordinates, ufv_lift_factors(...), p.shape, m.data)
    # ValueError "index can't contain negative values" with the fault; right is a lift, whose derivative is the tensor of v to 1e-15

`svals_clipped_by_rcond`. `test_singular_values` gives no `rcond`, and `test_rcond` does not look at the singular values.

    p, m = t.random_point(rng, tucker_ranks=3)
    ufv_lift_factors(p.frame.supercores, p.centers, p.shape, m.data, 0.0, rcond=0.3).tucker_svals[1]
    # 561.27, 0, 0 with the fault; 561.27, 83.11, 25.65 is right, the singular values of the tensor at mode 1

**Planted after the reading**, each to try one remark. They are not in the count of 26.

| Name | What | Backend file |
|---|---|---|
| `late_companion_check_dropped` | the check of the companion's row splits is dropped | yes: `test_refuses_another_companion` |
| `late_default_clip_far_too_low` | the default clip is `eps^2 max(m, n)`, not `eps max(m, n)` | yes, by `test_definition`; not by `test_a_point_of_lower_rank_than_its_cores`, which is there for it |
| `late_tied_default_clip_far_too_low` | the same for the group's filter | **no** |
| `late_default_clip_far_too_high` | the default clip is `1e-4 max(m, n)` | **no** |
| `late_two_axis_tied_filter` | the tied solve uses one filter along the second axis of `C` | **no** |

What the three do (`late_witness.py`, and `witness.py` for the last):

- *Tied clip too low.* Three tied modes with Tucker cores of rank one and random numbers: the group's `s / s[0]` is `1, 9e-17`. The filter times `s[0]` is `1, 1.1e16` with
  the fault; `1, 0` is right.
- *Clip too high.* A point with `s / s[0] = 1, 2.2e-7` at mode 0, no damping: `|S[0]^+| s[1]` is 0 with the fault; 1 is right.
- *Two axes.* A tied pair with `C = (2, 3)`, `K = (2,)`: elements `(c0, 1)` and `(c0, 2)` are lifted with the filter of `(c0, 0)`.

## 2. The reading

Marks: **S** several claims; **C** a correct implementation could fail; **I** an input that cannot show the mistake it is there for, or shows it by luck; **P** an identity
the test relies on; **H** a helper to study; **T** a claim made twice; **N** not a claim about the function.

| Test | Its claim in one line | Marks |
|---|---|---|
| `UtvCorewiseLift.test_definition` | `dPhi(D, L.., Hc)[dB, dG] = tensor of (V, H)`, legs open, no damping | I1, I2, P1 |
| `.test_the_ranks_that_are_not_minimal` | the input `SLACK` has `nU < nD` and `rR < rL` somewhere | N1 |
| `.test_tied` | if `V[i] = S[i] E` in a group, the same identity holds, and `dB` is one array over the group | S1, P2 |
| `.test_tied_least_squares` | `(M_g^T M_g + eps^2) dB = M_g^T V_g` | |
| `.test_refuses_what_does_not_fit` | one argument, or one part of it, of another size: `ValueError` | H3 |
| `.test_refuses_another_companion` | a companion of another width, or a group without a filter: `ValueError` | |
| `UtvCorewiseLiftTranspose.test_adjoint` | `<L v, y> = <v, L^T y>` at each place of `K + C`, `eps` 0 and 0.7 | |
| `.test_adjoint_of_the_tied_lift` | the same with groups, `eps` 0.7 | |
| `.test_refuses_what_does_not_fit` | as for the lift | |
| `.test_refuses_another_companion` | as for the lift | |
| `UfvLiftFactors.test_definition` | `P[i] = S[i]^{+eps}`, `Q[i] = T[i]^{+eps}`, `Q[d-1] = I`, `eps = damping * norm(X)` | S2 |
| `.test_singular_values` | the values returned are the singular values of `X` at its modes and inner bonds | P3 |
| `.test_rcond` | the same inverses, with values up to `rcond s[0]` counted as zero | |
| `.test_a_point_of_lower_rank_than_its_cores` | the default clip removes rounding: the pseudo-inverse of a rank-one tensor's factors, and 0 at the zero tensor | I3 |
| `.test_refuses_what_does_not_fit` | misfits of the frame, centers, shape and masks, and a negative damping: `ValueError` | S3 |
| `UfvTiedLiftFactors.test_filters` | `f_g = s / (s^2 + eps^2)` at the singular values of the group's joined matricization, 0 past the real levels | C1, I4, P4 |
| `.test_rcond` | the same with `rcond` | |
| `.test_a_point_of_lower_rank_than_its_cores` | as above, for the group's filter | I3 |
| `.test_lift` | the lift with the function's own factors is the damped solve at the group, at a mode alone and at the bonds, `H[d-1]` last | T1 |
| `.test_refuses_what_does_not_fit` | as for the untied function, and a negative damping | S3 |
| `Ut3CorewiseFrame.test_definition` | at `(B, G, G, G)` the tangent vector `(dB, dG)` is `dPhi(B, G)[dB, dG]`; and `L[d-1] = G[d-1]`, `R[0] = G[0]` | S4 |
| `.test_refuses_what_does_not_fit` | `d`, `n`, the stack or one bond differs: `ValueError` | |
| `Ut3CorewiseFrameMasks.test_definition` | the masks are `(mn, mn, mr, mr)` exactly | |
| `.test_refuses_what_does_not_fit` | `d` bonds in place of `d + 1`, or two stacks: `ValueError` | |

**S, several claims (5 tests).** None is hard to follow.

- S1: the derivative, and that the group has one `dB`. The second does not follow from the first, so both are wanted.
- S2: two families of matrices, the identity and `eps`, all in `assert_factors`. A red test does not say in its name which of them broke, but the line does.
- S3 (two tests): a negative damping is a value and not a misfit. It would read better as a test of its own.
- S4: the tensor cannot see `L[d-1]` and `R[0]`, so the last two lines are a claim about the stored cores. The docstring says so.

**C, a correct implementation could fail (1).**

- C1: the filter must be 0 past the group's real levels. This holds a returned array to something at its padding. The test gives its reason: the lift adds up all levels
  and is given no other way to know. The function's docstring promises it too. I would keep it. It would fail for an implementation that masks the levels in the lift.

**I, the input (4).**

- I1: no point that reaches the lift has `rL = rR` (`last_leg_left_mask`).
- I2: `one mode` has `rL < rR` only (`one_mode_width`).
- I3 (two tests): `low_rank_point` puts one number in every real slot. The arithmetic is then almost exact: over 300 seeds the second singular values are at most `5e-48` of
  the clip, and 1235 of 4200 are exactly 0. "At the level of rounding" is not what the input has. Random numbers in Tucker cores of rank one give `1e-18` to `1e-16` of
  the largest. For the group's filter nothing else sees a default clip that is far too low.
- I4: only a group whose first mode has fewer up slots than the group has levels can show a wrong count of levels. That is 36 of 200 draws in one case of `SHARED` and 14 of
  200 in the other, and the test does not assert that it has one.

**P, identities relied on (4).** All hold; the first two are used without the argument beside them.

- P1: the lift is exact without damping if `S[i] S[i]^+ = I` and `T[i]^+ T[i] = I`, that is, `S[i]` has full row rank and `T[i]` full column rank. A frame made from a random T3 has both.
- P2: with `V_g = M_g E`, `M_g dB = M_g M_g^+ M_g E = M_g E`, so each `S[i] dB = V[i]`, whatever the rank of `M_g`.
- P3: `X` at mode `i` is `D[i]^T S[i]^T` times a matrix with orthonormal rows, and at bond `i + 1` it is `T[i]` between two orthonormal factors, so the singular values are those of `S[i]` and `T[i]`.
- P4: the joined matricization of a group with one `D` is `D^T [S[i1]^T, S[i2]^T, ...]` times a block-diagonal matrix with orthonormal rows, so its singular values are those of `M_g`.

**H, helpers to study (3).**

- H1: `random_point` (16 lines) permutes the slots of all four edges and adds unreal ones in front. It is what gives the points gaps, and four lines of index work have to be read to trust it.
- H2: `companion` and `lift_factors` (19 lines each) build the lift's inputs by the definition, junk included. This keeps the tests of the lift apart from those of the
  factors, which is worth something: the three `boundary_*` faults fail only tests of the factors. But they are the hardest part of the file.
- H3: `misfits` (15 lines), with its condition `rL > rR`. The reason in its docstring is right: at `rL = 6`, `rR = 8` the transpose accepts a left mask of width 5 or 7.

**T, made twice (1).**

- T1: `UfvTiedLiftFactors.test_lift` repeats, composed, what `test_filters`, `UfvLiftFactors.test_definition` and `test_tied_least_squares` say apart. It is the only test that looks at the
  per-mode matrices of the tied factors, and the only one of the two functions together, so I would keep it.

**N, not about the function (1).**

- N1: `test_the_ranks_that_are_not_minimal` checks an input of another test. It holds at 200 of 200 seeds. Two lines in that test would do.

**Claims expected and not found (6).**

| Claim | Fault that shows it |
|---|---|
| the lift, and its transpose, at `rL = rR` | `last_leg_left_mask` |
| one mode with `rL > rR` | `one_mode_width` |
| the singular values do not depend on `rcond` | `svals_clipped_by_rcond` |
| a small singular value well above rounding is kept by the default clip | `late_default_clip_far_too_high` |
| a group at a point whose lower rank shows as rounding, `1e-16` and not `1e-48` | `late_tied_default_clip_far_too_low` |
| shared factors with two axes of `C` | `late_two_axis_tied_filter` |

The first three need a case in `POINTS` with `extra=(1, 0, 3, 3)`, one with one mode and `extra=(0, 1, 3, 1)`, and a line on `tucker_svals` and `bond_svals` in `test_rcond`.

**Lines** (not blank): 24 tests, 207 lines; 20 helpers, 184 lines, the assertions that tests share among them. There is no frontend file.

## 3. Remarks on the functions

- `ufv_lift_factors` refuses a negative damping given as a number and accepts one in an array: `np.array([-0.1, 0.1])` returns `eps = [-28.8, 19.0]`. The matrices are those of
  the absolute value, since only `eps^2` enters.
- The docstring of `ufv_tied_lift_factors` says that the frame's boundary legs must have size 1. The signature does not, and the tests have legs of sizes 2 and 3, where the function is right.
- The docstring of `ufv_lift_factors` says that the padded singular values are exactly 0. They are not always: without the clip, padding changes the result at three of the six points
  (`no_default_clip`). The clip removes them, so the result is right. The docstring of `ufv_tied_lift_factors` says "bit for bit" of its per-mode fields.
