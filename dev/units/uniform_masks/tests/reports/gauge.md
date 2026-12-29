# Tests of the gauge: `gauged`, `gauge_residual`, `is_gauged`

`tests/uniform/test_gauge.py` (16 tests) and `tests/uniform/test_backend_gauge.py` (9 tests). Together about 3 seconds. One test in each file is an expected failure (finding 1). They also pass at 20 other seeds, and the signature test mode has no new findings on them.

## Findings

**1. The gauge residual raises where an edge has no slots.** `utv_gauge_residual`, and so `gauge_residual` and `is_gauged`, takes a maximum over an array without entries when a width `nD`, `nU`, `rL` or `rR` is 0. There the products have no entries, and the maximum should be 0. The neighbours all answer: `gauged`, `frame_orthogonality_residual`, `tangent_coordinate_norm`. An edge of rank 0 stored at a width above 0 is fine.

```python
rng = np.random.default_rng(0)
none = ut3.UT3FrameMasks(*(np.zeros((edges, 0), dtype=bool) for edges in (3, 3, 4, 4)))
frame, _ = ref.random_frame(rng, masks=none)
v = ref.random_tangent(rng, frame, none)
ut3.gauged(v, none)                # fine
ut3.gauge_residual(v, none)        # ValueError: zero-size array to reduction operation maximum which has no identity
```

`test_edges_of_width_zero` in both files, marked as expected failures; it uses `nU = 0` alone, where the products with `H` are still there to be measured. `initial=0.0` in the two maxima repairs it: the checker tried it in a copy, and both tests pass. The ragged `tv_gauge_residual` raises in the same way, and there it takes only one edge of rank 0, since a ragged edge has no padding.

**2. The docstring of `utv_gauge_residual` says that the result is in `[0, 1]`.** That holds at an orthonormal frame, which the signature, rightly, does not ask for. At a random frame I saw 1.48. A clause would settle it.

**3. Both backend docstrings call the function "the uniform mirror of" the ragged one.** They do also state what is computed, so only the wording is out of date.

**4. Nothing written says that a vector with a nan is not gauged.** `is_gauged` answers False there, and `test_nan` holds it to that. A sentence in its docstring would settle it.

## Results that stand only in the tests

- **Gauged coordinates of a tensor are unique at an orthonormal frame.** So "the tensor stays, with its legs open, and the products are zero" is all of what `gauged` computes, and the tests compare with no other implementation. The argument: when the products are zero, the tensors of the `2d` chains are orthogonal to each other, and each has the norm of its coordinate, because all the cores around it are orthonormal. So the norm of the tensor is the norm of the coordinates. The difference of two gauged vectors of one tensor is gauged and has tensor zero, so it is zero.

## What the older tests check that is left out

| Older check | Why not here |
|---|---|
| Equality with the ragged functions, or with the residual as it was before a refactor | the expected value is the definition |
| Equal bits of the frontend and the backend, or of `scale=None` and the default | a wrapper wraps; numbers are compared to a tolerance |
| Under `jit` | belongs to the table in `tests/test_dispatch.py` |
| The orthogonal projection, `MANIFOLD.norm` and `inner`, dots, `normalized`, `tangent_allclose`, `tangent_pair`, units | other functions |

What they check of these functions is covered: a stack whose ranks vary, `K` and `C` at once, the zero vector, the scale of the vector, and `scale=` in its forms and its refusals. The near-cancelling difference that `scale=` is for is a case of its definition, `largest / max(norm, scale)`.

## The fault script

Every planted fault is seen, and the allowed changes stay green. "Nothing to change" for junk is because the script plants it only in some kinds of return. The tests read what comes back through the masks.

```
target: t3toolbox.uniform.tangent_vectors.gauged
tests:  tests/uniform/test_gauge.py
  unchanged                            green    3.0 s
  forget:masks                         red      3.6 s   wanted red    seen
  nudge                                green    2.6 s   wanted green  ok
  junk                                 green    2.8 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_vectors.gauge_residual
tests:  tests/uniform/test_gauge.py
  unchanged                            green    2.5 s
  forget:masks                         red      3.0 s   wanted red    seen
  nudge                                green    2.4 s   wanted green  ok
  junk                                 green    2.4 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_vectors.is_gauged
tests:  tests/uniform/test_gauge.py
  unchanged                            green    2.6 s
  forget:masks                         red      2.6 s   wanted red    seen
  ignore:atol                          red      2.6 s   wanted red    seen
  nudge                                green    2.6 s   wanted green  nothing to change
  junk                                 green    2.7 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.utv_operations.utv_oblique_gauge_projection
tests:  tests/uniform/test_backend_gauge.py
  unchanged                            green    2.6 s
  forget:frame_masks                   red      5.4 s   wanted red    seen
  ignore:who                           red      3.0 s   wanted red    seen
  nudge                                green    3.0 s   wanted green  ok
  junk                                 green    2.9 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.utv_operations.utv_gauge_residual
tests:  tests/uniform/test_backend_gauge.py
  unchanged                            green    2.9 s
  forget:frame_masks                   red      9.3 s   wanted red    seen
  ignore:scale                         red      2.6 s   wanted red    seen
  ignore:who                           red      2.5 s   wanted red    seen
  nudge                                green    2.3 s   wanted green  ok
  junk                                 green    2.8 s   wanted green  nothing to change
```

These tables are of the files after the revision below. Before it I also planted eight by hand in a copy of the library: the carry of the sweep dropped, the last core projected as well, no compensation through `U`, no absolute value in either family, `H[d-1]` counted, `H` not counted, `scale` in place of the norm and not as a floor. Each turned tests red in both files, except the last, which only the backend has.

## The guidance page and the reference module

- `random_frame(orthonormal=True)` draws masks until every element of the stack allows an orthonormal frame. With a stack `(2, 3)` that took 4 to 23 seconds at the four seeds I tried. I give the ranks by hand (`RANKS`, `masks_over_two_axes`), in both files. Drawing each stack element by itself until it fits would make it fast, and those helpers unnecessary.
- `every_slot(frame)` is now written out in several test files. It may be worth a place in the reference module.
- `RANKS`, `masks_over_two_axes`, `inputs`, `read_only`, `gauge_products` and `assert_same_tensors` stand in both files, written twice on purpose.

## After the check

The checker's report is `gauge_check.md`; the names f01, e1 and the numbers of the marks are its. Before and after: the frontend file 15 tests and 272 lines, now 16 and 288; the backend file 10 tests and 200 lines, now 9 and 199.

**Changed.** I planted f01, e1, e2, e3 and r12 (the last in my own version) in a copy of the library, and each now turns a test red, r12 in both files. So do r11, f05, f06, f09 and f12, whose tests were rewritten or removed.

| Item | What was done |
|---|---|
| f01, 11 | the test of `gauged` with `None` has a stack of two frames |
| r12, 15 | `test_very_large_and_very_small` in the backend file |
| e1, 14 | the coordinates given to `gauged` and to the projection are read-only, so writing into them raises |
| e2, 5, 12 | the third element of `RANKS` has rank 0 at the middle up edge alone, and something to project. In the frontend file the guard is now that no vector of the stack is gauged before |
| e3, 13 | `TestIsGauged.test_definition` runs over the same inputs as the residual: no stack, one, two and three axes |
| 1, 3 | the refusal has a test of its own. In unsafe mode the frame is now orthonormal to 1e-6, and the result is gauged with the tensor of `v`, to 1e-3. Any correct projection has that. What comes back at a frame far from orthonormal is no longer asserted |
| 4 | the index is written plainly; the claim stays (below) |
| 6 | the one large coordinate is 1e6 times the others, and the guard asks for 1e3 |
| 8 | `masks_over_two_axes` is a loop over the four families |
| 9 | `test_scale_none_and_zero` is gone. `None` was tested already, and `max(norm, 0)` is the norm |
| 10 | `test_a_difference_of_two_vectors_that_are_close` is gone: it follows from the definition of `scale`, and r11 is now seen by the test of very small vectors |

**Not taken.**

| Item | Why |
|---|---|
| 2, two claims in `test_default_atol` | they share one input and one table of answers, and that zero is not the default is a statement about the default |
| 4, a correct implementation could fail `test_nan` | a check that passes a nan is a mistake, whatever the formula. That it is written nowhere is now finding 4 |
| 7, the argument in the header | the checker agrees with it, and it is what makes the definition complete |
