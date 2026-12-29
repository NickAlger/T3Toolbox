# Tests of the checks of frames and points

`tests/uniform/test_frame_checks.py` (25 tests) and `tests/uniform/test_backend_frame_checks.py` (17 tests, one of them skipped, finding 1). Together 3 to 5 seconds. They also pass at 8 other seeds, and the signature test mode has no findings on them.

## Findings

**1. `ufv_centers_consistency_residual` can run forever on finite cores whose products overflow.** The docstring of the ragged function it calls promises `nan` for both numbers there. The guard `_zero_stack_elements_that_are_not_finite` looks at the cores given, so an `inf` that arises inside the sweep reaches numpy's SVD, which for some matrices raises (that is caught), for some gives `nan`, and for some never returns. On cores of size 1e200, 2 of the 25 seeds I tried hung (5 and 11), each in the SVD of a `(20, 5)` matrix with an `inf` and no `nan`. That one SVD, alone in numpy, hangs too.

```python
np.seterr(all='ignore')
rng = np.random.default_rng(5)
frame, masks = ref.random_frame(rng, junk=0.0)
p = ref.random_tangent(rng, frame, masks, junk=0.0, cls=ut3.UT3BasePointSupercores)
ufv_centers_consistency_residual(tuple(1e200 * A for A in frame.supercores), tuple(1e200 * A for A in p.centers), p.shape, masks.data)     # does not return
```

It is `test_a_norm_that_is_too_large_a_number`, marked as skipped and not as an expected failure, since it would hang the run. The input is extreme; what is bad is that the process hangs in place of an answer. The hang has since been confirmed in the frontend function too. By the code, the ragged `fv_centers_consistency_residual` has the same path; that one I did not run. The older test of this case (`test_finite_cores_whose_products_overflow_give_nan_for_their_stack_element_only`) passes for its one draw.

**2. The docstring of `base_point_allclose` does not say that frames and centers are compared separately**, each with its own size: `|f - g| <= atol + rtol max(|f|, |g|)` for the frames, and the same for the centers. One norm over all six arrays would be another function: with orthonormal frames, which have size about 1, it would call `x` and `2 x` close when `x` is small enough. The code does the right thing and the tests hold it to that. A sentence in the docstring would settle it.

**3. Two backend docstrings define the uniform function by the ragged one.** `ufv_frame_orthogonality_residual`: "the per-element oracle is the ragged one via `to_t3frame`". `ufv_centers_consistency_residual`: "equal to it on each stack element's real part", with the definition only in the ragged docstring. The uniform layer is now defined on its own.

## Results that stand only in the tests

- **A consistent point without the library** (`consistent_point`). Take the cores `B_i, G_i` of a T3 and invertible diagonal matrices `P_k, Q_k` at the bonds and `S_i` at the Tucker edges. Then `L_i = P_i^-1 G_i P_{i+1}`, `R_i = Q_i^-1 G_i Q_{i+1}`, `Hc_i = P_i^-1 G_i Q_{i+1}`, `U_i = Hc_i S_i`, `Vc_i = S_i^-1 B_i`, `D_i = B_i`. In every one of the `2d` networks the matrices cancel at the inner edges, and what is left is the T3 with `P_0^-1` on its left leg and `Q_d` on its right one.
- **One center times 1.5 gives the residual `0.5 |x|`**, with `x` the original point, also for the last TT center: that one *is* the point, so the point becomes `1.5 x` and the others stay.

## What the older tests check that is left out

| Older check | Why not here |
|---|---|
| Equality with the ragged function or the ragged classes | the expected value is the dense definition |
| The same bits with and without junk in the padding | every input has junk, and the value is compared with the definition |
| Single precision; dtypes | not a subject now |
| Frames made by the library pass | a claim about `orthogonal_representations`, and belongs to its tests |
| Private helpers: the guard for nan, the failure path of the SVD, the stacking of the two numbers | what they are for is tested on the public function: a nan or an inf in one element of the stack |
| No other backend function calls a checker | a search of the source, not what a function computes. It names both layers, so it needs a home when `tests/backend/test_frame_consistency.py` goes |
| Minimal ranks; `frames_equal` | other families |

Taken over from them, in my own way: a `D_i` of another scale than the cores above it, twelve modes of size 100 (no dense tensor), the zero point, nan and inf, sizes whose square is not a number.

## The fault script

Every planted fault is seen, and the allowed changes stay green. "Nothing to change" is right: a yes or no has no rounding to nudge, and no function here returns a T3 with padding. These tables are of the files as they are after the revision below.

```
target: t3toolbox.uniform.tangent_vectors.frame_orthogonality_residual
tests:  tests/uniform/test_frame_checks.py
  unchanged                            green    3.3 s
  forget:masks                         red      3.7 s   wanted red    seen
  nudge                                green    3.2 s   wanted green  ok
  junk                                 green    3.2 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_vectors.frame_is_orthogonal
tests:  tests/uniform/test_frame_checks.py
  unchanged                            green    3.3 s
  forget:masks                         red      3.5 s   wanted red    seen
  ignore:atol                          red      3.7 s   wanted red    seen
  nudge                                green    3.1 s   wanted green  nothing to change
  junk                                 green    3.2 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_vectors.base_point_consistency_residual
tests:  tests/uniform/test_frame_checks.py
  unchanged                            green    3.3 s
  forget:masks                         red      3.6 s   wanted red    seen
  nudge                                green    3.2 s   wanted green  ok
  junk                                 green    3.2 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_vectors.base_point_is_consistent
tests:  tests/uniform/test_frame_checks.py
  unchanged                            green    3.4 s
  forget:masks                         red      3.5 s   wanted red    seen
  ignore:rtol                          red      3.4 s   wanted red    seen
  ignore:atol                          red      3.4 s   wanted red    seen
  nudge                                green    3.1 s   wanted green  nothing to change
  junk                                 green    3.1 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_vectors.frame_allclose
tests:  tests/uniform/test_frame_checks.py
  unchanged                            green    3.3 s
  forget:masks                         red      4.8 s   wanted red    seen
  ignore:rtol                          red      4.5 s   wanted red    seen
  ignore:atol                          red      4.6 s   wanted red    seen
  nudge                                green    3.1 s   wanted green  nothing to change
  junk                                 green    3.1 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_vectors.base_point_allclose
tests:  tests/uniform/test_frame_checks.py
  unchanged                            green    3.3 s
  forget:masks                         red      4.8 s   wanted red    seen
  ignore:rtol                          red      4.4 s   wanted red    seen
  ignore:atol                          red      4.6 s   wanted red    seen
  nudge                                green    3.2 s   wanted green  nothing to change
  junk                                 green    3.2 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual
tests:  tests/uniform/test_backend_frame_checks.py
  unchanged                            green    2.2 s
  forget:frame_masks                   red      5.2 s   wanted red    seen
  nudge                                green    2.0 s   wanted green  ok
  junk                                 green    2.0 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.ufv_operations.ufv_centers_consistency_residual
tests:  tests/uniform/test_backend_frame_checks.py
  unchanged                            green    2.2 s
  forget:frame_masks                   red      4.0 s   wanted red    seen
  nudge                                green    2.0 s   wanted green  ok
  junk                                 green    2.1 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.ufv_operations.ufv_supercores_allclose
tests:  tests/uniform/test_backend_frame_checks.py
  unchanged                            green    2.3 s
  ignore:atol                          red      2.7 s   wanted red    seen
  nudge                                green    2.0 s   wanted green  nothing to change
  junk                                 green    2.1 s   wanted green  nothing to change
```

## The guidance page and the reference module

- The page says to mark a wrong function's test as an expected failure. For a function that does not return, that does not work; I skipped it.
- `consistent_point` may be worth moving to the reference module: other functions of a point will need one. The backend tests use the simplest case, `D = Vc = B` and `U = L = R = Hc = G`.
- `largest_deviation`, and the tensors of the centers, are in both files, written twice on purpose.
- For a frame of random cores the largest entry of `|Q^T Q - I|` is nearly always on the diagonal and positive. So the ordinary random input is weak for that residual, which the checker showed and I had not seen.

## After the check

The checker's report is `frame_checks_check.md`; the names o04, A1 and so on are its. Before and after: the frontend file 21 tests and 410 lines, now 25 and 460; the backend file 12 tests and 201 lines, now 17 and 258.

**Changed.** I planted these faults again in a copy of the library, and each now turns a test red.

| Item | What was done |
|---|---|
| o04, o05, A1 | `test_short_or_slanted_columns` in both files: two columns of length 1/2, and two of length one that are not orthogonal, in each of the four families. The expected 0.75 and 0.6 are written down |
| i01, o12 | `test_a_frame_of_rank_zero`: orthonormal at `atol=0`, with edges stored at width 2 and at width 0. In the backend file `test_edges_of_width_zero` |
| a07 | `test_a_distance_of_zero` for `frame_allclose`, `base_point_allclose` and `ufv_supercores_allclose` |
| i06, a13, A2 | with `None`, numbers past the mode sizes do not count: added to the three tests of `None`, for the residual with an orthonormal frame |
| b10 | the line for `rtol=0.0` in the test of the default of `base_point_allclose` |
| q5, A4 | two frames or points that do not fit are also tried with `None` for the masks, where only the two can refuse each other |
| A3 (i08) | the name in an error is matched as a whole word, so the backend's `ufv_` name does not pass for it |
| a11 | `test_very_large_and_very_small` in the backend file |
| F11 | `TestMasksThatDoNotFit` in the backend file |
| D | `distance_and_size` is now the norm of the real entries in one long vector, without einsum; the backend test does the same. `two_points` is gone. The docstring of `consistent_point` states the six formulas |

**Not taken.**

| Item | Why |
|---|---|
| c25, one element that overflows leaves the others | it needs an overflow inside the sweep, which may hang (finding 1), and which draws hang may depend on the LAPACK at hand. It belongs with the repair: when the skipped test is turned on, give it a stack of two |
| q8, a nan in `L[d-1]` or `R[0]` | a frame with a nan in it is not a frame, and either answer about a point there is defensible |
| B, several claims in one test | the parts of each share one input and read in a few lines; split, they would repeat it. `TestNan` does not name the function in its title, but the failing line does |
| C, `test_scaled_cores` is about rounding | kept, as the checker advises. **For the library:** the docstring promises rounding level only for centers the library built, and could say that the scale of a Tucker core does not matter |
| E, residual 0 of consistent centers in three tests | each is there for another reason: the definition, the rounding, the size |
