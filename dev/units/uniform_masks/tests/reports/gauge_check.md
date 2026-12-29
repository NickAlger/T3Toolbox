# A check of the tests of the gauge: `gauged`, `gauge_residual`, `is_gauged`

The tests: `tests/uniform/test_gauge.py` (15 tests) and `tests/uniform/test_backend_gauge.py` (10 tests). Unplanted, both files pass, with one expected failure in each.

## 1. The faults

38 faults, chosen before the test files were opened. Each changes a result or a refusal on a valid input, and leaves others right. **One was seen by no test: `f01`.** Of the 26 planted in the backend's own functions and in the masks they share (`p`, `m`, `r`), the backend file missed one, `r12`, which the frontend file sees. The frontend has no `scale=`, so it cannot see `r13` to `r15`.

`P` is `utv_oblique_gauge_projection` and `R` is `utv_gauge_residual`, both in `backend/algebra/utv_operations.py`. The rest is in `uniform/tangent_vectors.py`, except `m01` (`ufv_masking.py`) and `f04` (`ufv_operations.py`). A dash: the backend does not call the code.

| Fault | Where | Frontend file | Backend file |
|---|---|---|---|
| p01 the padding of `R` is read | P | seen | seen |
| p02 the padding of `L` is read | P | seen | seen |
| p03 the last TT coordinate is projected too when `d = 1` | P | seen | seen |
| p04 the last TT coordinate is projected too when the right leg is wider than one | P | seen | seen |
| p05 the carry has shape `(rL, rL)`: right when `rL = rR` | P | seen | seen |
| p06 the carry has one stack axis: right for a stack with at most one axis | P | seen | seen |
| p07 the coordinates are returned as they came if any edge of any element has rank 0 | P | seen | seen |
| p08 the new `V` is written into the caller's array | P | seen | seen |
| p10 no compensation through `U` at the last mode when `d > 1` | P | seen | seen |
| m01 the masks are spread over `K` inside `C` instead of outside | `_masks_over_stack` | seen | seen |
| r01 the norm reads the padding | R | seen | seen |
| r02 the norm reads what is past the mode sizes | R | seen | seen |
| r03 `H[d-1]` is counted when `d = 1` | R | seen | seen |
| r04 `H[d-1]` is counted when the right leg is wider than one | R | seen | seen |
| r05 of the TT products only the first is counted | R | seen | seen |
| r06 the last Tucker product is not counted when `d > 1` | R | seen | seen |
| r07 no absolute value in the TT products | R | seen | seen |
| r08 the norm is the larger of those of `V` and `H` | R | seen | seen |
| r09 all of `K` is divided by its largest norm | R | seen | seen |
| r10 a zero vector gives nan | R | seen | seen |
| r11 a norm below 1 counts as 1 | R | seen | seen, only by `test_a_difference_of_two_vectors_that_are_close` |
| r12 the square of the norm underflows | R | seen | **not seen** |
| r13 `scale` replaces the norm instead of being a floor | R | no such argument | seen |
| r14 of an array `scale` the largest entry is used for all | R | no such argument | seen |
| r15 the shape of `scale` is not checked | R | no such argument | seen |
| r16 the padding of `L` is read | R | seen | seen |
| f01 `masks=None` works only without a stack `C` | `gauged` | **not seen** | - |
| f02 `masks=None` takes the boundary legs to have rank one | `gauge_residual` | seen | - |
| f03 only the first element of the stack must be orthonormal | `_require_orthogonal_frame` | seen | - |
| f04 the check of the frame does not look at `U` and `R` | `ufv_frame_orthogonality_residual` | seen | - |
| f05 no check of the frame | `gauged` | seen | - |
| f06 the frame is checked in unsafe mode too | `gauged` | seen | - |
| f07 a covector is accepted | `gauged` | seen | - |
| f08 an orthonormal frame is asked for | `gauge_residual` | seen | - |
| f09 one verdict for the whole stack | `is_gauged` | seen | - |
| f10 `atol=0.0` is taken for the default | `is_gauged` | seen | - |
| f11 the default `atol` is 1e-5 | `is_gauged` | seen | - |
| f12 `<` for `<=` | `is_gauged` | seen | - |

Two candidates turned out not to be faults and are not counted. Reading the padding of `U` in P changes only padding in the result. Leaving out the `match_types` of P changed nothing in my battery, because the masking functions it calls check the same shapes (I did not run the tests on it).

### Not seen

**f01.** `gauged(v, None)` is called once, at a frame without a stack.

```python
M = ut3.UT3FrameMasks(*(np.ones((n, 2, w), bool) for n, w in ((2, 2), (2, 2), (3, 2), (3, 2))))
f, _ = random_frame(np.random.default_rng(0), (4, 5), (2,), masks=M, orthonormal=True)
v = random_tangent(np.random.default_rng(1), f, M)
ut3.gauged(v, None)      # planted: ValueError, "... disagree on the number of axes of C"
                         # right: a gauged vector, residuals 6e-17 and 9e-17
```

**r12, in the backend file only.** Same residual for `1e-200 * v` as for `v`: 0.216 in my draw. The planted copy divides by a norm that has underflowed to 0. The backend file has no test of very large or very small vectors.

### Three more, planted after reading, to check a suspicion

They are not in the count, since I knew the tests. No test in either file saw any of them.

| Fault | Input | Planted | Right |
|---|---|---|---|
| e1 P writes both new arrays into the caller's | any | `v` is changed by `gauged(v, masks)` | `v` is as it was |
| e2 P leaves a stack element as it is if that element has an edge of rank 0 | three modes, all ranks 2 but the up rank of the middle mode, which is 0 | residual 0.31 before, 0.31 after | 6e-17 after |
| e3 `is_gauged` answers True for a stack with no axis, or with more than two | a random vector, no stack | True | False |

## 2. The reading

`f` is the frontend file, `b` the backend file. The marks are the numbers of the list below.

| Test | Its claim | Marks |
|---|---|---|
| f `TestGauged.test_definition` | `w = gauged(v)` has the frame and the tensor of `v`, and `D[i] W[i]^T = 0`, `L[i]^T H[i] = 0` for `i < d-1` | 5, 7, 8 |
| f `TestGauged.test_without_masks_every_slot_is_real` | the same with `None` for masks that are true everywhere | |
| f `TestGauged.test_a_frame_that_is_not_orthonormal` | one core of one element times 1.1 is refused; in unsafe mode the tensor stays | 1, 3 |
| f `TestGauged.test_orthonormal_at_the_slots_that_are_real` | the frame is judged through the masks: with `None` its junk makes it not orthonormal | |
| f `TestGaugeResidual.test_definition` | residual = largest entry of the `2d - 1` products / norm of the coordinates | |
| f `TestGaugeResidual.test_each_product_counts` | the same for a vector with one array that is not zero, for each of the `2d` | |
| f `TestGaugeResidual.test_zero` | residual of 0 is 0 | |
| f `TestGaugeResidual.test_very_large_and_very_small` | residual of `s v` = residual of `v` for `s` = 1e200, 1e-200 | |
| f `TestGaugeResidual.test_without_masks_every_slot_is_real` | the definition with `None` | |
| f `TestGaugeResidual.test_edges_of_width_zero` | the definition when the width `nU` is 0 (expected failure) | |
| f `TestIsGauged.test_definition` | `is_gauged(v, atol)` = (residual <= atol), just below and just above each residual | |
| f `TestIsGauged.test_default_atol` | the default `atol` is 1e-9, or what `safety.safe` sets, 1e-9 in unsafe mode; and zero is not the default | 2 |
| f `TestIsGauged.test_nan` | a nan at a real slot gives False | 4 |
| f `TestWhatTheFunctionsRefuse.test_masks_that_do_not_fit` | masks of another width, `d` or stack, bare arrays, and no masks are refused by all three functions | |
| f `TestWhatTheFunctionsRefuse.test_what_is_not_a_vector` | a covector and a point are refused | |
| b `TestUtvObliqueGaugeProjection.test_definition` | the tensor stays, and the products are zero | 5, 8 |
| b `TestUtvGaugeResidual.test_definition` | residual = largest entry / norm | |
| b `TestUtvGaugeResidual.test_each_product_counts` | the same for a vector with one array 1000 times the others | 6 |
| b `TestUtvGaugeResidual.test_scale` | residual = largest entry / max(norm, scale), for four shapes of `scale` | |
| b `TestUtvGaugeResidual.test_scale_none_and_zero` | `scale` of `None` or 0 gives largest entry / norm | 9 |
| b `TestUtvGaugeResidual.test_a_difference_of_two_vectors_that_are_close` | for `a - b` with `b` near `a`: residual > 1e-9 alone, < 1e-12 with the norm of `a` as `scale` | 10 |
| b `TestUtvGaugeResidual.test_zero` | residual of 0 is 0, with `scale` `None` or 0 | |
| b `TestUtvGaugeResidual.test_edges_of_width_zero` | the definition when the width `nU` is 0 (expected failure) | |
| b `TestUtvGaugeResidual.test_refuses_a_scale_of_another_shape` | a `scale` that does not broadcast to `K + C`, or would add to it, is refused | |
| b `TestMasksThatDoNotFit.test_refused` | masks of another width, `d` or stack are refused, naming the function or `who` | |

### The marks

**Several claims in one test (2)**

1. `test_a_frame_that_is_not_orthonormal`: the refusal, and what is computed in unsafe mode.
2. `test_default_atol`: the default in three modes, and that `atol=0.0` is not the default. The docstring needs two sentences. It is the only test that saw f10, f11 and f12.

**A claim that a correct implementation could fail (2)**

3. `test_a_frame_that_is_not_orthonormal`, the unsafe half. The signature asks for an orthonormal frame, and nothing says what comes back without one. That the tensor stays is true of this algorithm, for the reason in `gauge.md`, which holds. Another algorithm that is right at every orthonormal frame need not keep it.
4. `test_nan`. No signature or docstring says what a nan does. The answer follows if the residual is formed and compared with `<=`. An implementation that asks whether some product exceeds `atol * norm` answers True and agrees on all finite input.

**An input that cannot show the mistake it is there for (2)**

5. The rank-0 element of `RANKS`, in `test_definition` of `gauged` and of the projection. It has only `V[1]`, and `D[1]` has rank 0 there, so every product is empty and the vector is gauged before the call: its residual is 0.0 at each of the three seeds I printed. It shows that rank 0 does not disturb the other elements (p07 is seen), and not that a vector with an edge of rank 0 is projected (e2 is not). The guard takes the largest residual over the stack, so it does not notice. Ranks 2 everywhere but the middle up edge, which is 0, leave something to project.
6. `test_each_product_counts` in the backend file guards its draw with `largest > 100`. With both files' seeds moved, 40 times, that guard failed once and nothing else failed. At the seed in the file it passes.

**A bound or an identity the test proves for itself (1)**

7. The header of the frontend file: at an orthonormal frame, two gauged vectors of one tensor are equal, so "the tensor stays and the products are zero" is all of the result. The argument holds, open legs and rank 0 included: for two different chains, the first mode where they differ pairs `D` with `V` or `L` with `H`, which gives zero. I also compared the norm of the tensor with that of the coordinates on the test's inputs at 30 seeds: equal to rounding.

**A helper that had to be studied (1)**

8. `masks_over_two_axes` with `RANKS`, in both files: a double `zip`, an indexed array and a `moveaxis` in one expression. `gauge.md` gives the reason: drawing such a stack takes 4 to 23 seconds. Also slow to read, though not a helper: `coordinates[k][-k, 1]` in `test_nan`, where `-k` picks the first mode for `V` and the last for `H`.

**A claim made twice (1)**

9. `test_scale_none_and_zero`, its `None` case: this is the "no stack" case of `test_definition`.

**An input made by a neighbour of the function (1; not on the brief's list)**

10. `test_a_difference_of_two_vectors_that_are_close` makes its vectors with `utv_oblique_gauge_projection`. With p01, p02 and p05 planted in the projection, this test of the residual is red too. It should not simply go: it is the only backend test that saw r11.

**A claim I expected and did not find (5)**

11. `gauged` with `None` at a stack of frames (f01).
12. `gauged` on a vector that has both an edge of rank 0 and something to project (e2).
13. `is_gauged` without a stack, the commonest input, and with a stack of more than two axes (e3). Its tests use `K = (3,)` with `C = (2,)`, or `K` alone.
14. `gauged` leaves its argument as it was (e1). Nothing in the docstring promises it. It matters for the tests: the expected tensor is computed from `v` after the call, so a function that overwrites `v` is compared with its own result.
15. The backend residual of very large and very small vectors (r12). The frontend file has the claim.

### Other observations

- The expected failures fail for the reason given. In a copy with `initial=0.0` in the two maxima of `utv_gauge_residual`, both tests pass, and so does the rest of both files.
- I found nothing that asserts equal bits, reads padding, compares with the ragged layer or tests the sentence of an error.

### Helpers against tests

Lines that are not blank, docstrings included. Helpers are module-level functions and constants, `setUp`, and the `assert_...` methods.

| File | Helpers | Tests |
|---|---|---|
| `test_gauge.py` | 74 | 122 |
| `test_backend_gauge.py` | 46 | 94 |
