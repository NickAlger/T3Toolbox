# Shared factors: `retract`, `project_ambient`, `transport`: report

Tests: `tests/uniform/test_shared_retract_project_transport.py` (frontend, 23 tests, 5 to 17 seconds depending on how busy the machine is, no expected failures). Also green at six other seeds.

`project_ambient` and `transport` are tested by their definition: the result is gauged, and its tensor is `Q Q^T Z`, where the columns of `Q` span the tied tangent
space. `Q` is built from the derivatives of the tensor along every tied change of the cores. `retract` is tested by what a good truncation has: tied factors, ranks
within the point's, an error bound, exactness where the ranks suffice, and second order.

## Findings about the library

No wrong number was found. Three smaller things:

**1. `transport` fails if the new point has more stack axes than the old frame.** It is the fault known from `ut3.MANIFOLD.transport`, which has the same backend
function and an expected failure in `test_project_ambient_transport.py`, so it has no second test here. Run: `C_G = ()`, `K_G = (2,)`, `C = (2,)`, legs that fit,
gives `ValueError: mask_y has shape ...` (the message of that fault).

**2. Some refusals do not name the function called.** A companion of another geometry or point is refused as `UT3SharedManifoldGeometry: the companion
(shared_data=) ...`, and groups that do not fit as `validate_sharing: ...`, by all three. The tests ask for the word `shared_data` in the first and for the type of
the error only in the second.

**3. `docs/retraction_order.md` says that its argument does not cover the shared retraction, whose order "is measured".** An argument is below. If it is found
right, the page could have it.

## Results that stand only in these tests

**The shared retraction is of second order** (`TestRetract.test_second_order`). The checker went through it and agrees. The condition is that of the page, with the unfolding at a
Tucker edge replaced by the matricizations of the group side by side: its nonzero singular values at `X` are as many as the ranks allow. `T` is the tied tangent
space.

- The bonds are truncated as without sharing, so the page's argument holds for them: each step changes the tensor by `O(t^2)`, and by `O(t^3)` within the full
  tangent space, which contains `T`.
- The group. Let `A_i` be the matricization of the current tensor at mode `i` of the group, and `P` the projection onto the leading left singular vectors of
  `[A_i]_i`. A tied T3 lies within `O(t^2)` of the current tensor, and `P` is the best projection for `[A_i]_i`, so every `(1 - P) A_i` is `O(t^2)`: the size.
- The part in `T`. A vector of `T` has the matricization `D^T B_i + D_g^T Y_i` at mode `i`, where `X_i = D^T Y_i` and `D_g` is the same for the whole group. The
  range of `D^T` is in that of `P` up to `O(t)`, so the first term contributes `O(t^3)`. The second gives, summed over the group, the product of `D_g^T` with
  `(1 - P) sum_i A_i Y_i^T`. Since `Y_i = D A_i + O(t)` and `D^T = P D^T + O(t)`, this is `(1 - P) (sum_i A_i A_i^T) P D^T + O(t^3)`, and `P` commutes with the
  sum, so the first part is zero. It is zero for the sum only, not for each mode: this is where the vectors have to be tied.
- Projecting the modes one after another in place of all from the same tensor changes the dropped part by terms with `(1 - P)` at two modes. They are `O(t^2)` in
  size, and a vector of `T` has only `O(t)` there.

Run at 8 seeds, `t` from 1e-3 to 1e-4 (relative to the point): the error falls by a factor of 100, its part in `T` by 997 to 1003.

**The error bound** `g + b` is that of `test_t3svd.py::test_sharing_truncation_bounds`, with the tails of several groups (modes that are alone included) together in
`g`: projecting the modes of all groups makes an error whose square is at most the sum over the groups. In 480 random retractions the error was at most 0.91 of
`g + b`. It was also below the root of `g^2 + b^2`, which is not a bound (row 89 of the findings).

**A vector that is not tied, in unsafe mode**, is retracted from a short step (1e-4). There the bound is of size `|v|^2`, so it tells the projection of `v` from another
tied vector. With a step of size one the bound was too loose to notice that `retract` had left out the gauge before it ties.

## What the older tests check that is not here

| Older test | Left out | Why |
|---|---|---|
| `TestUniformSharedGeometry` | equal optimizer paths and models of the two layers, the regularizer's use of the companion | fitting, not these functions; and agreement with the ragged layer is not asserted |
| the same, `test_one_layer_per_call` | mixed layers in one call | the shared core space, and the old classes that serve both layers |
| `TestUniformSharedTangentStacked` | equality with the ragged retraction | the stacks `K` and `C` are tested here against dense tensors |
| the same | ranks of the result equal to the point's | the function promises "at most". A rank lost where it matters breaks the error bound, exactness and the order |
| `TestTheGeometriesRefuse` | nothing for these functions | |

After reading them one test was added: masks left out (`TypeError`). `TestSharedManifold.test_projections` compares `transport` to the same point with `project_tied`;
here that case is tested by its definition (`test_from_a_frame_of_the_same_widths`), added after the check.

## The fault script

```
retract                                                     project_ambient                                              transport
  unchanged           green                                   unchanged              green                                 unchanged           green
  forget:masks        red    wanted red    seen               forget:masks           red    wanted red    seen             forget:v_masks      red    wanted red    seen
  ignore:shared_data  red    wanted red    seen               forget:z_masks         red    wanted red    seen             forget:masks        red    wanted red    seen
  nudge               green  wanted green  ok                 ignore:left_boundary   red    wanted red    seen             ignore:shared_data  red    wanted red    seen
  junk                green  wanted green  ok                 ignore:right_boundary  red    wanted red    seen             nudge               green  wanted green  ok
                                                              ignore:shared_data     red    wanted red    seen             junk                green  nothing to change
                                                              nudge                  green  wanted green  ok
                                                              junk                   green  nothing to change
```

Every line is as wanted. `ignore:shared_data` is seen by the refusals of a wrong companion only: a right one changes no number. `junk` changes nothing for the two
projections because the script fills the padding of T3s only.

Planted by hand, all red: each of the three without its companion (so without sharing), `retract` without the check that `v` is tied, `retract` without the gauge.

The signature mode (`T3TOOLBOX_TYPE_TEST_MODE`) gives 6 findings on this file, all on the committed list.

## The guidance and the reference module

- As earlier families asked: a consistent point with tied down cores and gaps in its masks is missing. `random_point` here makes one from the library's `base_point`
  by moving the slots, 20 lines. So the points here depend on `base_point` (tested in `test_shared_tied.py`), and their frames
  are those of T3s only, not of any ranks.
- The brief gives the report's folder as `test_reports/`, which was empty. The earlier reports are in `tests/reports/`.

## After the check

The file has 23 tests (21 before) and 515 lines (477 before). All 29 faulty copies of the check, and `late_a21`, were run against the revised file: 28 of the 30 turn it
red. The two that do not, a13 and a28, are below.

**Changed**

| Item | Change |
|---|---|
| a02, a01, input (1) | `random_tied` adds another multiple of `D[i]` at each mode and takes it out of `H[i]`: the same tensor, with coordinates that are tied only after they are gauged. a01 now also turns `test_second_order` red |
| input (2) | the redundant case has `tt_ranks=[2, 4, 4, 1]`, and the test asserts which of its cases has a rank above what the tensor needs |
| a18, input (3) | `test_boundary_matrices` has `rL = rR`, and each matrix comes once for all and once for each element |
| a20, `late_a21`, input (4) | new test `test_from_a_frame_of_the_same_widths`: `v` at the frame of `p` itself, and at another frame with its widths |
| two axes in `C`, rank zero | the table `POINTS` of the two projections has a stack `(2, 3)`, and there and in `test_truncation` a group has rank zero in one element of a stack. `tangent_space` allows empty blocks |
| several claims | the gauge has a test of its own, `test_left_orthogonal`; an untied vector is one test for the refusal and one, with a name that says so, for what unsafe mode computes |
| own bounds (A), (C) | the docstrings give the step for several groups, the condition on the singular values, and why projecting the modes one after another changes nothing |
| a claim made twice | `test_accept_what_is_good` is gone |
| `random_point` | written out core by core, without `map` over parallel lists |

The tied tangent space is now computed once for each point and not once for each call, which made the file faster.

**Not taken**

- **a13, input (5)**, a group of three in the refusals. The comparison of the masks is one function for all members, and `test_shared_tied.py` tests it at the third mode.
- **a28**, a badly determined factor. The solve is that of `project_tied`, and `test_shared_tied.py` tests it there.
- **One mode.** With one mode nothing is shared, and the functions are those of `ut3.MANIFOLD`, whose tests have it.
- **`base_point` under every input.** A consistent orthonormal point written in the test would be longer than `random_point` and harder to read. It belongs in the
  reference module, if anywhere.
- **`calls`, `assert_refused`, `with_core`.** They serve five tests of three functions each. Written out, the refusals would be longer and no plainer.
- **The proof (C) in `docs/retraction_order.md`.** I agree that it belongs there; the page is not mine to change. It is finding 3.
