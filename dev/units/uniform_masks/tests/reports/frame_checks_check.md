# A check of the tests of the checks of frames and points

Of `tests/uniform/test_frame_checks.py` (21 tests) and `tests/uniform/test_backend_frame_checks.py` (12 tests, one of them skipped). The faults were written down before
the test files were opened, except q5 and q8. Both files pass on the library as it is, also with their seeds shifted by 100, 200, ..., 1000.

## The faults

81 faults: 79 planted before the reading, 2 after it. 70 are seen and 11 are not: o04, o05, o12, i01, i06, c25, a07, a13, b10, q5, q8. Each was first shown to change
an answer or a refusal on a valid input. The 11 were also run with the seeds shifted by 100, ..., 500 (q8 by 100 and 200): o04 and o05 are seen at one shift of the
five, by luck of the draw, and the others at none.

*Where*: F is `uniform/tangent_vectors.py`; B and R are `ufv_operations.py` and `fv_operations.py` of the backend. *Seen*: how many tests turn red, or which one if it
is alone. The last column is empty for a fault in the frontend. The frontend always has Tucker centers, so c18 and c19 cannot be asked of it.

| | What is wrong | Where | Seen by the frontend file | Seen by the backend file |
|---|---|---|---|---|
| | **the orthogonality residual** | | | |
| o01 | left Gram compared with the incoming bond's mask | B | yes, 3 | yes, 2 |
| o02 | right Gram compared with the outgoing bond's mask | B | yes, 3 | yes, 3 |
| o03 | identity of the padded width, not of the rank | B | yes, 2 | yes, by `test_orthonormal` alone |
| **o04** | only the diagonal of the Gram looked at | B | **no** | **no** |
| **o05** | sign of the deviation kept: too short a core passes | B | **no** | **no** |
| o06 | the last left core not looked at | B | yes, 3 | yes, 2 |
| o07 | the first right core not looked at | B | yes, 2 | yes, 2 |
| o08 | the up cores not looked at | B | yes, 5 | yes, 2 |
| o09 | the worst element of the stack for every element | B | yes, 6 | yes, 2 |
| o10 | the same along the last of two stack axes | B | yes, 3 | yes, 2 |
| o11 | entries past the mode sizes read | B | yes, 3 | yes, 3 |
| **o12** | no initial value: an edge stored with width 0 fails | B | **no** | **no** |
| o13 | Frobenius norm of the deviation, not the largest entry | B | yes, 4 | yes, 2 |
| o14 | sum over the four families | B | yes, 3 | yes, 2 |
| o15 | down Gram compared with the mask of the first stack element | B | yes, 2 | yes, 2 |
| o16 | up cores masked at the up edge alone: padding of the bonds read | B | yes, 4 | yes, 3 |
| | **`frame_is_orthogonal`** | | | |
| **i01** | `<` in place of `<=` | F | **no** |  |
| i02 | atol=0.0 taken as not given | F | yes, by `test_default_atol` alone |  |
| i03 | one element that is not orthonormal makes all False | F | yes, 3 |  |
| i04 | the default atol ignores safety.safe | F | yes, by `test_default_atol` alone |  |
| i05 | an atol below the default is raised to it | F | yes, by `test_default_atol` alone |  |
| **i06** | with masks=None the entries past the mode sizes are read too | F | **no** |  |
| i07 | not (residual > atol): a nan at a real slot passes | F | yes, by `test_no_check_passes` alone |  |
| i08 | `frame_orthogonality_residual` does not check its own arguments | F | yes, 2 |  |
| | **consistency** | | | |
| c01 | the Tucker centers not looked at | B | yes, 6 | yes, 2 |
| c02 | the TT centers not looked at where Tucker centers are given | R | yes, 4 | yes, 3 |
| c03 | the last Tucker center not looked at | R | yes, 3 | yes, 2 |
| c04 | the first TT center not looked at | R | yes, 4 | yes, 2 |
| c05 | the TT centers not masked | B | yes, 6 | yes, 3 |
| c06 | the Tucker centers not masked | B | yes, 7 | yes, 3 |
| c07 | the TT centers masked with the right bond before their site | B | yes, 6 | yes, 3 |
| c08 | the boundary legs closed with ones | R | yes, 4 | yes, 2 |
| c09 | the frame not masked | B | yes, 7 | yes, 3 |
| c10 | one element with a nan makes every element nan | R | yes, by `test_no_check_passes` alone | yes, by `test_numbers_that_cannot_be_had` alone |
| c11 | an element with a nan gets residual 0 | R | yes, by `test_no_check_passes` alone | yes, by `test_numbers_that_cannot_be_had` alone |
| c12 | the largest norm of the stack sets every element's tolerance | F | yes, 2 |  |
| c13 | rtol and atol swapped | F | yes, 2 |  |
| c14 | max(atol, rtol norm) in place of the sum | F | yes, by `test_definition` alone |  |
| c15 | `<` in place of `<=` | F | yes, by `test_the_zero_point` alone |  |
| c16 | rtol=0.0 taken as not given | F | yes, by `test_default_rtol` alone |  |
| c17 | a ratio compared: 0/0 at the zero point, and atol relative | F | yes, 2 |  |
| c18 | d = 1 without Tucker centers fails | R | cannot be asked | yes, by `test_definition` alone |
| c19 | Vc=None read as Tucker centers that are zero | B | cannot be asked | yes, by `test_definition` alone |
| c20 | root of the sum of squares over the centers, not the largest | R | yes, 5 | yes, 2 |
| c21 | no scaling of the two Tucker cores before they are factored: a small point loses digits | R | yes, 2 | yes, by `test_scaled_cores` alone |
| c22 | the norm is that of the first center's tensor, not of the point | R | yes, by `test_definition` alone | yes, 2 |
| c23 | the norm is that of `Hc[d-1]`, right at an orthonormal frame only | R | yes, 2 | yes, 4 |
| c24 | the residual returned relative to the norm | F | yes, 3 |  |
| **c25** | an element on which the SVD fails makes every element nan | R | **no** | **no** |
| c26 | the default rtol ignores safety.safe | F | yes, by `test_default_rtol` alone |  |
| c27 | Tucker centers read past the mode sizes | B | yes, 7 | yes, 3 |
| | **`frame_allclose` and `ufv_supercores_allclose`** | | | |
| a01 | the smaller norm sets the tolerance | B | yes, 2 | yes, by `test_definition` alone |
| a02 | the first one's norm sets it | B | yes, 2 | yes, by `test_definition` alone |
| a03 | the second one's norm sets it | B | yes, 2 | yes, by `test_definition` alone |
| a04 | the largest norm of the stack sets every element's tolerance | B | yes, 3 | yes, by `test_definition` alone |
| a05 | the same along the last of two stack axes | B | yes, 2 | yes, by `test_definition` alone |
| a06 | max(atol, rtol size) in place of the sum | B | yes, 2 | yes, by `test_definition` alone |
| **a07** | `<` in place of `<=` | B | **no** | **no** |
| a08 | each family judged on its own | B | yes, 2 | yes, 2 |
| a09 | the last mode not compared | B | yes, 2 | yes, by `test_definition` alone |
| a10 | the largest entry in place of the 2-norm | B | yes, 2 | yes, by `test_definition` alone |
| a11 | norms from squares: numbers of 1e-200 square to zero | B | yes, by `test_default_rtol` alone | **no** |
| a12 | frame_allclose compares the padding | F | yes, 5 |  |
| **a13** | with masks=None the entries past the mode sizes are compared | F | **no** |  |
| a14 | frame_allclose: rtol=0.0 taken as not given | F | yes, by `test_default_rtol` alone |  |
| a15 | frame_allclose: the default rtol ignores safety.safe | F | yes, by `test_default_rtol` alone |  |
| a16 | frame_allclose: its arguments not checked, so two mode sizes are accepted | F | yes, 3 |  |
| | **`base_point_allclose`** | | | |
| b01 | the frames not compared | F | yes, 3 |  |
| b02 | the centers not compared | F | yes, 4 |  |
| b03 | or in place of and | F | yes, 4 |  |
| b04 | atol not passed on to the frames | F | yes, by `test_definition` alone |  |
| b05 | atol not passed on to the centers | F | yes, by `test_definition` alone |  |
| b06 | rtol not passed on to the frames | F | yes, by `test_definition` alone |  |
| b07 | rtol and atol swapped for the frames | F | yes, by `test_definition` alone |  |
| b08 | frame and centers under one norm: the centers of a small point do not count | F | yes, 2 |  |
| b09 | the padding of the centers compared | F | yes, 2 |  |
| **b10** | rtol=0.0 taken as not given | F | **no** |  |
| b11 | the Tucker centers not compared | F | yes, 3 |  |
| b12 | the default rtol ignores safety.safe | F | yes, by `test_default_rtol` alone |  |
| | **planted after the reading** | | | |
| **q5** | with masks=None two frames of other mode sizes are not refused | F | **no** |  |
| **q8** | a nan in the last left core, which no center's tensor has in it, makes the residual nan | R | **no** | **no** |

One fault is seen by the frontend file and missed by the backend file, though it is in a backend function: a11.

Two more were dropped, since they change no refusal: without the `match_types` of `ufv_frame_orthogonality_residual` or of `ufv_centers_consistency_residual`, masks that do
not fit are still refused, by the masking functions they call.

### The eleven that no test saw

Each snippet was run on the library and on the faulty copy. In all of them:

```python
Frame, Point, Masks = ut3.UT3FrameSupercores, ut3.UT3BasePointSupercores, ut3.UT3FrameMasks
rng = np.random.default_rng(0)
f, m = ref.random_frame(rng);  p = ref.random_tangent(rng, f, m, cls=Point)
```

**o04, only the diagonal of the Gram matrix looked at.** Two rows of length one that are not orthogonal.

```python
G = np.array([[[[1.0], [0.0]]]])                                       # one mode, legs of size 1
g = Frame(np.array([[[1.0, 0.0], [0.6, 0.8]]]), np.ones((1, 1, 1, 1)), G, G, (2,))
ut3.frame_orthogonality_residual(g, None)                              # faulty: 0.0.  Right: 0.6
```

**o05, the sign of the deviation kept**, `max(G - I)` for `max|G - I|`.

```python
f, m = ref.random_frame(rng, orthonormal=True)
ut3.frame_is_orthogonal(Frame(0.5 * f.supercores[0], *f.supercores[1:], f.shape), m)       # faulty: True.  Right: False, the residual is 0.75
```

These two are the ones that matter: a frame that is plainly not orthonormal passes. Why the tests miss them is under mark A.

**i01 and a07, `<` in place of `<=`.** Where the number compared is exactly zero, an `atol` or `rtol` of zero is met.

```python
none = Masks(*(np.zeros((k, 2), dtype=bool) for k in (3, 3, 4, 4)));  e, _ = ref.random_frame(rng, masks=none)
ut3.frame_is_orthogonal(e, none, atol=0.0)                             # i01, faulty: False.  Right: True, there is no core to deviate
ut3.frame_allclose(f, f, m, rtol=0.0)                                  # a07, faulty: False.  Right: True, |f - f| = 0
```

**i06 and a13, with `masks=None` the entries past the mode sizes are read.** `None` says that every slot is real; the mode sizes still hold.

```python
every = Masks(*(np.ones(s, dtype=bool) for s in ((3, 3), (3, 2), (4, 2), (4, 3))))
g, _ = ref.random_frame(rng, N=8, masks=every, orthonormal=True)
ut3.frame_is_orthogonal(g, None)                                       # i06, faulty: False.  Right: True
f, _ = ref.random_frame(rng, N=8);  D = f.supercores[0].copy();  D[..., 7] += 1.0
ut3.frame_allclose(f, Frame(D, *f.supercores[1:], f.shape), None)      # a13, faulty: False.  Right: True, no mode has 8 entries
```

**b10, `rtol=0.0` of `base_point_allclose` taken as not given.**

```python
q = Point(f, tuple((1 + 1e-10) * A for A in p.centers))
ut3.base_point_allclose(p, q, m, rtol=0.0)                             # faulty: True.  Right: False
```

`test_definition` passes `rtol=0.0`, but beside an `atol` within 1e-6 of the distance, where 1e-9 of the size changes nothing. The tests of the default for the other
three functions have a line for this; the one of `base_point_allclose` does not.

**o12, an edge stored with width 0 is an error.**

```python
none = Masks(np.zeros((3, 0), dtype=bool), np.zeros((3, 0), dtype=bool), np.zeros((4, 2), dtype=bool), np.zeros((4, 2), dtype=bool))
e, _ = ref.random_frame(rng, masks=none)
ut3.frame_is_orthogonal(e, none)                                       # faulty: ValueError, max of an empty array.  Right: True
```

**c25, one stack element whose products overflow makes every element nan.**

```python
x, mx = ref.random_t3(np.random.default_rng(1), stack=(2,), junk=0.0);  mB, mG = mx.data
B, G = (A.copy() for A in x.supercores);  B[:, 1] *= 1e200;  G[:, 1] *= 1e200
ufv_centers_consistency_residual((B, G, G, G), (B, G), x.shape, (mB, mB, mG, mG))[1]       # faulty: [nan, nan].  Right: [91.2, nan]
```

This draw returns; others may not (the skipped test). I ran the skipped test under a time limit: it had not returned after 40 seconds.

**q5, two frames of other mode sizes not refused where `masks=None`.**

```python
f, _ = ref.random_frame(rng, N=7)
ut3.frame_allclose(f, Frame(*f.supercores, (4, 5, 7)), None)           # faulty: False, an answer.  Right: ValueError
```

**q8, a nan in a core that no center's tensor contains.** The docstring of the ragged function: nan "in a core that is read". `L[d-1]` and `R[0]` are not.

```python
x, mx = ref.random_t3(rng);  (B, G), (mB, mG) = x.supercores, mx.data;  L = G.copy();  L[-1] = np.nan
ut3.base_point_is_consistent(Point(Frame(B, G, L, G, x.shape), (B, G)), Masks(mB, mB, mG, mG))      # faulty: False.  Right: True
```

The input is odd, and this matters least.

## The reading

`Q` runs over the cores of a frame as matrices, `T` over the tensors of the centers, `x` is the point, `D = |f - g|` and `S = max(|f|, |g|)`, per element of the stack.

| Test | Its claim in one line | Marks |
|---|---|---|
| **Frontend** | | |
| `TestFrameOrthogonalityResidual` | | |
| `test_definition` | the residual is `max \|Q^T Q - I\|` | input (A1) |
| `test_each_core_counts` | the same where one core alone is not orthonormal, for each core in turn; and 0 for an orthonormal frame | input (A1), several (B) |
| `test_without_masks_every_slot_is_real` | `None` means masks that are true everywhere | input (A2) |
| `TestFrameIsOrthogonal` | | |
| `test_definition` | the answer is `residual <= atol`, tried a millionth on either side; with masks and with `None` | |
| `test_default_atol` | the default `atol` is 1e-9, or that of `safety.safe`; and 0.0 is not the default | several (B) |
| `TestBasePointConsistencyResidual` | | |
| `test_definition` | the residual is `max \|T - x\|`, legs open | |
| `test_each_center_counts` | one center times 1.5 gives `0.5 \|x\|`, for each center in turn; and 0 for a consistent point | several (B), helper (D) |
| `test_without_masks_every_slot_is_real` | `None` means masks that are true everywhere | |
| `TestBasePointIsConsistent` | | |
| `test_definition` | the answer is `max \|T - x\| <= atol + rtol \|x\|`, tried on either side; with masks and with `None` | |
| `test_default_rtol` | the default `rtol` is 1e-9, or that of `safety.safe`; for `\|x\|` of 1e-200, 1, 1e200; and 0.0 is not the default | several (B) |
| `test_the_zero_point` | `x = 0` and every `T = 0` is consistent | |
| `TestFrameAllclose` | | |
| `test_definition` | the answer is `D <= atol + rtol S`, tried on either side, in both orders | |
| `test_default_rtol` | the default `rtol`, as above; padding does not count; 0.0 is not the default | several (B) |
| `test_without_masks_every_slot_is_real` | a difference at a slot that is not real counts with `None`, and not with the masks | |
| `TestBasePointAllclose` | | |
| `test_definition` | `D <= atol + rtol S` for the frames and for the centers, each with its own `S` | helper (D) |
| `test_default_rtol` | the default `rtol`, as above, for centers of size 1e-200, 1, 1e200 | several (B) |
| `test_without_masks_every_slot_is_real` | as for frames, for each of the six arrays | |
| `TestNan` | | |
| `test_no_check_passes` | a nan at a real slot gives `False` in its element and leaves the others, for four functions | several (B) |
| `TestWhatTheFunctionsRefuse` | | |
| `test_masks_that_do_not_fit` | masks of another width, `d` or stack: `ValueError`; bare or missing: `TypeError` | input (A3) |
| `test_two_that_do_not_fit` | two frames of other sizes: `ValueError` | input (A4) |
| `test_the_wrong_kind` | an argument of another class: `TypeError` | |
| **Backend** | | |
| `TestUfvFrameOrthogonalityResidual` | | |
| `test_definition` | the residual is `max \|Q^T Q - I\|` | input (A1) |
| `test_each_core_counts` | the same where one core is a hundred times larger, for each core in turn | input (A1) |
| `test_orthonormal` | 0 for an orthonormal frame | |
| `TestUfvCentersConsistencyResidual` | | |
| `test_definition` | the numbers are `max \|T - x\|` and `\|x\|`, with `Vc` and without | |
| `test_consistent_centers` | `(0, \|x\|)` for the cores of a T3; one center times 1.5 gives `0.5 \|T\|`, and 1.5 times the norm if it is the last TT center | several (B), twice (E) |
| `test_scaled_cores` | a factor moved from `D_i` to the cores above keeps the residual at 0 | could fail (C), twice (E) |
| `test_many_modes` | 12 modes of size 100: 0, and 0.01 with one center times 1.01 | twice (E) |
| `test_numbers_that_cannot_be_had` | a nan or an inf in one element gives nan for both numbers there, and leaves the other | |
| `test_a_norm_that_is_too_large_a_number` (skipped) | nan for both where `\|x\|` overflows | not run |
| `test_refuses_no_tt_centers` | `Hc = None`: `ValueError` | |
| `TestUfvSupercoresAllclose` | | |
| `test_definition` | the answer is `D <= atol + rtol S`, tried on either side, in both orders | |
| `test_refuses_arrays_of_other_shapes` | shapes that numpy would broadcast, or another number of arrays: `ValueError` | |

**A. Inputs that cannot show the mistake they are there for (7 tests).**
- A1, four tests: the definition and "each core counts" of the residual, in both files. For a core of random numbers the largest entry of `|Q^T Q - I|` is on the diagonal
  and positive. It was off the diagonal in 3 and negative in 2 of 1100 elements of the frontend's `test_definition` (100 seeds), and in 4 and 1 of 360 of its
  `test_each_core_counts` (30 seeds). So "max |.|" is tested as "the longest column". Two inputs would do: an orthonormal frame with one core times 0.5, and one with
  two columns of length one that are not orthogonal.
- A2: in `TestFrameOrthogonalityResidual.test_without_masks_every_slot_is_real` reading the entries past the mode sizes changes the expected value at none of 100 seeds. With
  `junk=1.0` the largest deviation is in a larger core than `D`. This is i06. An orthonormal frame with every slot real and junk past the modes shows it.
- A3: `test_masks_that_do_not_fit` looks for the function's name in the error. `ufv_frame_orthogonality_residual` contains `frame_orthogonality_residual`, so for the six
  misfits of the masks the backend's error passes for the frontend's. With i08 only the `TypeError` cases turned red.
- A4: in `test_two_that_do_not_fit` five of the seven cases (the stack, `nD`, `nU`, `rL`, `rR`) are wrong in two respects: the second frame does not fit the masks either, and
  the masks alone would refuse it. Only `shape` and `N` test the two against each other. With `None` for the masks all seven would.

**B. Several claims in one test (8).** The four tests of a default (its value, what `safety` does to it, the size or the padding, zero), `TestNan`, and the three that say
both "0 when all is well" and "this much when one is off". All of them read easily. In `TestNan` a red test does not name the function, though its line number does.

**C. A claim that a correct implementation could fail (1).** `test_scaled_cores` is about rounding: an implementation that is right in exact arithmetic but factors the two Tucker
cores without scaling them (c21) fails it. The docstring promises rounding level "on centers the library built", and these are not. I would keep it: it is
the only backend test that sees c21, and a function that measures a residual should have one. It would help if the docstring claimed as much.

**D. Helpers that had to be studied (3).**
- `consistent_point`: the matrices `p, q, s` at the edges have to be followed through the four families. The argument holds (below).
- `distance_and_size`: a one-line norm with two einsum patterns, "D or V first". It stands again, written out, in the backend's `test_definition`.
- `two_points`: returns four things, the last a list of two pairs, and the test then makes two more points from them.

**E. A claim made twice (1).** That consistent centers have the residual 0: `test_consistent_centers`, `test_scaled_cores` and `test_many_modes`. Each has a reason of its own
(the definition, rounding, size), so it is mild.

**F. Claims expected and not found (11).**
1. An entry of `Q^T Q` off the diagonal (o04).
2. A core that is too short (o05).
3. A number that is exactly zero meets a tolerance of zero (i01, a07). The zero point has such a test for `base_point_is_consistent`.
4. `rtol=0.0` of `base_point_allclose` is zero (b10).
5. With `None`, entries past the mode sizes do not count, in the residual of a frame and in the two `allclose` (i06, a13).
6. With `None`, two frames that do not fit are refused (q5).
7. An edge stored with width 0 (o12). The library is right there today, for the four functions that answer yes or no.
8. An element that overflows leaves the others (c25). It depends on what is done about the skipped test.
9. A nan in `L[d-1]` or `R[0]` does not reach the consistency of a point (q8).
10. In the backend file, `ufv_supercores_allclose` on numbers whose squares are not numbers (a11). Only the frontend file sees it.
11. In the backend file, masks that do not fit their frame. Both residuals refuse them today.

**Bounds and identities that the tests prove for themselves.** They hold.
- `consistent_point`: at each inner edge a diagonal matrix meets its inverse, in every one of the `2d` chains, so all give the T3 with `1/p_0` on its left leg and `q_d` on its
  right one. By running: the largest `|T - x| / |x|` over 200 seeds is 8e-16.
- One center times `1 + e` gives `e |x|`, with `x` the original point, also for the last TT center: then the point moves and the others stay.
- A left core times `1 + e` has the residual `2e + e^2`; the test says `2e`, and `e^2` is far below what it needs.

**The skipped test.** It names a real defect, and it checks nothing while it is skipped. It has one element and no stack, so even if it ran it would not see c25.

**Lines**, blank lines and imports left out:

| | Helpers, `setUp` included | Constants | Tests |
|---|---|---|---|
| `test_frame_checks.py` | 83 | 10 | 223 |
| `test_backend_frame_checks.py` | 33 | 6 | 110 |
