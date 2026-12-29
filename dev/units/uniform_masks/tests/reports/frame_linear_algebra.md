# Tests of linear algebra at a uniform frame

Files: `tests/uniform/test_frame_linear_algebra.py` (28 tests, two of them expected failures) and `tests/uniform/test_backend_frame_linear_algebra.py` (6
tests). About 3.5 s together, most of it importing. They were also run with eight other sets of seeds, and once in the mode that checks signatures (no new findings).

## Findings about the library

**1. Two frames that differ only by rounding are often refused as "different frames"** (expected failure `test_one_frame_up_to_rounding_of_a_zero`). It concerns
`tangent_add`, `cotangent_add`, `tangent_coordinate_dot`, `cotangent_coordinate_dot`, and by the code every function that checks for one frame.
`safety._arrays_allclose` calls `np.allclose` with `atol=0`, so each entry is compared relative to itself: 0 and 1e-16 are two numbers, however large the
rest of the core is, and an entry of 1e-7 with an error of 1e-15 already misses the tolerance of 1e-9.

    x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    p, masks = ut3.MANIFOLD.base_point(x, x_masks)
    q, _ = ut3.MANIFOLD.base_point((x * 3.0) / 3.0, x_masks)
    ut3.tangent_add(ut3.UT3TangentSupercores.zeros(p.frame), ut3.UT3TangentSupercores.zeros(q.frame), masks)     # ValueError at 20 of 50 seeds

At those 50 seeds no entry of the two frames differed by more than 1.4e-15. With ranks that are not minimal, `(4, 4, 4)` and `(1, 4, 4, 1)`, it was 48 of 50,
the frames within 2.8e-13. `ut3.frame_allclose(p.frame, q.frame, masks)` is true at all 50 seeds of the first case.

**2. `v / s` overflows for a tiny `s`** (expected failure `test_a_tiny_divisor`): it is computed as `v * (1 / s)`, so `(v * 1e-305) / 1e-310` is not finite. The
same as findings 25 and 63, in a third class.

**3. `zeros_like` does not check its argument** (no test). A point, a frame or a T3 gives an `AttributeError` that names neither the function nor the argument.
`zeros` and the other functions of the family raise a `TypeError` that does.

    ut3.UT3TangentSupercores.zeros_like(p)      # AttributeError: 'UT3BasePointSupercores' object has no attribute 'tangent_stack_shape'

**4. `utv_scale` fails on a Python number** (no test). For coordinates without a stack, `s=2.0` passes `match_types` and then fails with
`TypeError: 'float' object is not subscriptable`. The signature says an array, and `np.array(2.0)` and `np.float64(2.0)` work. Either the check should refuse the
float by name or the function should take it.

**5. `tangent_unit` and `ufv_coordinates_unit`: what an index may be** (no test, since what is meant is not settled).

| Index | Now | Stated |
|---|---|---|
| past the padded width or past the last mode | `IndexError` from numpy, which does not name the function | "one that is not real raises `ValueError`" |
| a list inside, `(True, 0, (0, [0, 1, 3], 0))`, the three slots real | three entries are 1 | one entry; the signature says a sequence of integers, which is not checked |
| negative | counts from the end | nothing |

**6. A docstring in terms of the old layer.** `ufv_coordinates_unit` and `ufv_point_coordinates` are described as "the uniform twin of" a ragged function.

## Results that stand only in the tests

None. What is tested is the definition, entry by entry. For `as_tangent` it is the tensor with open legs, that of `L[0], ..., L[d-2], Hc[d-1]` over the `D`, and
the gauge conditions. The points there have random centers that do not describe one tensor, so another center in its slot gives another tensor.

That the coordinate dot is the inner product of the tensors for gauged vectors at an orthonormal frame is not tested here: it follows from the definition,
and is a theorem about gauged coordinates, not about this function.

## What the older tests check that these do not

| Older test | Why not here |
|---|---|
| agreement with the ragged layer (`test_vector_space_ops_match_ragged`, `TestCoordinateMetricVsRagged`) | No longer required; the definition is tested |
| the result's frame is the same object (`test_ops_preserve_the_frame`) | Its real slots are compared instead |
| `test_zeros_is_additive_identity`, `(2 v) - v = v`, `v + v = 2 v`, linear combinations as dense tensors | Follow from the definitions |
| `test_add_requires_same_masks`, `test_precondition_same_structure_different_masks` | The old classes hold their masks. Now one set of masks is given for both operands |
| a call that mixes the ragged and the uniform layer | The wrong kind is refused by class; tested with the uniform classes |
| `ufv_corewise_inner` and its robustness to junk | `utv_corewise_inner`, tested in `test_backend_core_space_vectors.py` |
| `sum_tangents`, `randn`, `normalized`, `allclose`, `pair`, `riesz`, saving, the converters, the rest of `TestTangents` | Functions of other families |

One case was added after reading them: the masks of a T3 given for those of a frame. The errors of `u + v` and `u - v`, which name `tangent_add` and
`cotangent_add`, are not in the table of functions but are tested here.

## The fault script

| Function | Fault | Result |
|---|---|---|
| `zeros` | `ignore:stack` | red, seen |
| `tangent_add`, `cotangent_add`, `tangent_unit`, `tangent_coordinate_dot`, `tangent_coordinate_norm`, `cotangent_coordinate_dot` | `forget:masks` | red, seen |
| `ufv_coordinates_unit` | `forget:frame_masks`, `ignore:who` | red, seen |
| `zeros_like`, `*`, `/`, `-`, `as_tangent`, `ufv_point_coordinates`, `utv_scale` | none that the script can plant | |

`nudge` stayed green for all fifteen, as wanted. `junk` had nothing to change: these functions return no masks.

Nine faults planted by hand in the frontend were all seen: `as_tangent` with the first TT center or the last Tucker center; no check of the frames, a check
that reads the padding, and one that forgets `R`; `-v` on `H` alone; a dot without `V`; the norm as the root of the dot (it overflows); covector zeros of the
vector class.

## The guidance page and the reference module

- The masks that `None` stands for have to be written out in each file about frames (`all_real` here), and so does a pair `(V, H)` with its padding set to zero
  (`real_part`). Both could be in the reference module.
- The `junk` change of the fault script knows the padding of a T3 returned with its masks. It has no effect on a tangent vector.

## After the check

The check is `frame_linear_algebra_check.md`. The faults it found unseen were planted again after the changes; all are now seen by the frontend file, and f21 and
f26, which are in the backend, by the backend file too. The fault script was run again on the fifteen functions, with the results of the table above.

| What the check found | What changed |
|---|---|
| f21, an entry real at the first stack element only; f26, `V` of the width `nD` | The masks of the unit vector tests have one slot that is real in the whole stack, the others at random, and `nD = 2`, `nU = 3` |
| f07, `0.0 * v` loses `K` | A test, `test_times_zero`, with a stack `K` |
| f08, `2.0 / v` is taken | A test, `test_a_number_over_a_vector_is_refused` |
| f32, the masks of element `k` for those of `c` | The input of one mode has `K = (2,)` on `C = (2,)` |
| f33, the covector dot gauges the vector | An orthonormal frame, the vectors not gauged, among the inputs of the two dots |
| A check of the frames for equal bits is not seen | A test, `test_one_frame_up_to_rounding`: every entry times `1 + 1e-14`. The expected failure is now about a zero entry, and named for it |
| The tensors of `test_tensor` have no entries where a leg has rank 0 | The first element has both legs of rank 0 and the second both of the width, so the second has a tensor |
| The unit vector tests claim two things and are nested deep | Two tests in each file, the value and the refusal, over one list of entries |
| `test_two_that_do_not_fit` has to be worked out | Its docstring says which arrays have which width |

Not taken:

- `test_two_frames`, two claims. That the same input is refused in safe mode and computed in unsafe mode is one statement about a numerical precondition.
- `test_what_a_refusal_names`, two claims, one of them made twice. It is about `who`, and each refusal has a message of its own that has to carry it; the default
  name is the other value of that argument.
- `test_at_a_frame_on_jax` stays here. It compiles nothing, and which library `zeros` uses is part of what it returns. The core-space vectors have the same test.
