# `to_dense`, `norm` and `inner` of a uniform T3: a check of the tests

Checked: `tests/uniform/test_to_dense_norm_inner.py` (frontend, 20 tests) and `tests/uniform/test_backend_to_dense_norm_inner.py` (backend, 16 tests, two of
them expected failures). On the tree as it stands both files pass, in about 2.5 s each, and also with every seed moved, at 12 other seeds.

## 1. The faults

32 faults, all written down and planted before the test files were opened. Each was first shown to change a result, or to lose a refusal, on a valid input,
against dense arrays contracted in plain numpy. It was confirmed once that the faulty copy is the package the tests import.

**26 were seen by at least one file; 6 by neither.** The frontend file saw 22, the backend file 15, both 11. Where a fault sits in the frontend, or in the masks, the
backend file cannot be expected to see it ("not its subject").

Where: F `uniform/tucker_tensor_train.py`; in `backend/algebra/`: L `ut3_linalg.py`, C `ut3_conversions.py`, M `ut3_masking.py`, T `tt_operations.py`, R `t3_linalg.py`;
B `backend/base/linalg.py`.

| Fault | What is wrong | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `none_masks_from_other` | `inner`: `y_masks=None` takes the masks of `x` where the widths agree | F | **not seen** | not its subject |
| `same_slots_first_element` | `inner`, open leg: the real slots are compared in the first stack element only | M | **not seen** | not its subject |
| `matrix_square_transposed` | `inner`: a square left matrix is transposed | L | **not seen** | **not seen** |
| `matrices_one_mode` | `inner`: with one mode, a right matrix loses the left one | L | **not seen** | **not seen** |
| `modes_first_only` | entries past the mode sizes are read as real if mode 0 fills the stored width | M | **not seen** | **not seen** |
| `vector_stack_order` | a closing vector for each element is read in the wrong order if the stack has two axes | T | **not seen** | **not seen** |
| `open_masks_swapped` | `to_dense`: an open leg is cut with the other leg's mask | F | seen | not its subject |
| `open_prefix` | `to_dense`: an open leg is cut to its first `k` slots, not its `k` real ones | F | seen | not its subject |
| `open_stack_left_only` | `to_dense`: a stack with an open right leg is not refused as it should be | F | seen | not its subject |
| `none_masks_prefix_leg` | `masks=None`: the right leg has one real slot | F | seen | not its subject |
| `norm_boundaries_swapped` | the two boundary arguments of `norm` exchanged | F | seen | not its subject |
| `norm_zipper_unmasked` | `norm(use_orthogonalization=False)` forgets the masks | F | seen | not its subject |
| `inner_unchecked` | the structural check of `inner` dropped | F | seen | not its subject |
| `same_slots_counts` | open legs with equally many real slots pass | M | seen | not its subject |
| `same_slots_min_width` | a real slot past the other leg's width passes | M | seen | not its subject |
| `same_slots_left_only` | the right legs are not compared | L | seen | not its subject |
| `mode_width_of_x` | `y` stored with a wider mode axis than `x` fails | L | seen | not its subject |
| `pad_matrix_in_front` | a matrix between legs of two widths is padded at the wrong end | L | seen | seen |
| `matrix_first_element` | of a matrix for each element, the first is used for all | L | seen | seen |
| `ones_double` | `inner` of single precision is returned in double | L | seen | seen |
| `norm_zipper_open_ignored` | `norm(use_orthogonalization=False)` closes open legs | L | seen | seen |
| `inner_zipper_open_ignored` | `inner(use_orthogonalization=False)` ignores open legs and matrices | L | seen | seen |
| `norm_overflow` | the default `norm` squares a number out of range | L | seen | seen |
| `zipper_not_evened` | `norm(use_orthogonalization=False)`: cores of uneven scale overflow on the way | L | seen | seen |
| `zero_gives_nan` | the norm of a zero tensor is nan | B | seen | seen |
| `wide_tucker_not_orthogonal` | `norm` is wrong where the Tucker width is above the mode width | L | seen | seen |
| `squash_right_one_mode` | with one mode, closing the right leg undoes the closing of the left | T | seen | seen |
| `evening_rounded_each` | `use_orthogonalization=False` is off by a power of 2 on about half of random inputs | R | seen | seen |
| `shape_too_large` | `ut3_to_dense` accepts a mode size above the stored width | C | not its subject | seen |
| `modes_not_read` | `ut3_norm`, `ut3_inner` read what is stored past the mode sizes | L | not its subject | seen |
| `open_widths_unchecked` | `ut3_inner` accepts open legs of two widths | L | not its subject | seen |
| `squash_in_place` | the backend overwrites the first TT core of its argument | T | not its subject | seen, by accident: `test_boundary_legs` of `ut3_norm` calls it twice on one `x` |

### The six that no test saw

`x, m = ref.random_t3(rng, ...)` with `ref = _uniform_reference` and `rng = np.random.default_rng(0)` made anew for each. "Right" is the dense contraction, and what the tree returns.

```python
# none_masks_from_other
x, mx = ref.random_t3(rng, junk=1.0);  y, _ = ref.random_t3(rng, junk=1.0)
ut3.inner(x, y, mx, None)                                    # right: 2828.27        faulty: 61.82

# same_slots_first_element
x, mx = ref.random_t3(rng, stack=(2,));  y, my = ref.random_t3(rng, stack=(2,))
mr = ref.with_legs_of(my, mx).tt_edge_mask.copy();  mr[0, 1] = np.roll(mr[0, 1], 1)      # the left legs differ in element 1 only
ut3.inner(x, y, mx, ut3.UT3Masks(my.tucker_edge_mask, mr), 'open')
                                                             # right: ValueError     faulty: two numbers, no error

# matrix_square_transposed
x, mx = ref.random_t3(rng, legs=(5, 3));  y, my = ref.random_t3(rng, legs=(5, 3));  M = rng.standard_normal((5, 5))
ut3.inner(x, y, mx, my, M)                                   # right: 449.18         faulty: -279.22

# matrices_one_mode
x, _ = ref.random_t3(rng, (4,), junk=1.0);  y, _ = ref.random_t3(rng, (4,), r=6, junk=1.0);  L, R = rng.standard_normal((2, 5, 6))
ut3.inner(x, y, None, None, L, R)                            # right: 60.63          faulty: 38.31

# modes_first_only
x, m = ref.random_t3(rng, shape=(6, 5, 4), N=6)
ut3.norm(x, m)                                               # right: 38.06          faulty: 10902326.01

# vector_stack_order
x, m = ref.random_t3(rng, stack=(2, 3));  v = rng.standard_normal((2, 3, x.r))
ut3.norm(x, m, v)   # right:  [[107.9, 3.79, 71.6], [18.99, 50.82, 574.15]]
                    # faulty: [[107.9, 8.24, 9.75], [48.13, 31.43, 574.15]]
```

Why they pass unseen:

- `none_masks_from_other`: `None` is only ever given for both operands at once.
- `same_slots_first_element`: the refusal is tried without a stack.
- `matrix_square_transposed`: the only square matrix in either file is a right one (backend, "open and a matrix").
- `matrices_one_mode`: the one-mode input is used at the default boundaries only.
- `modes_first_only`: `random_t3` stores one more mode slot than any mode needs, and no test overrides that downwards. So no input has a mode that fills the width.
- `vector_stack_order`: every closing vector or matrix given for each element stands on the stack `(2,)`.

## 2. The reading

The kinds of mark: **A** several claims, or none that fits a line; **B** a claim that a correct implementation could fail; **C** an input that cannot show its mistake;
**D** a bound that the test proves for itself; **E** a helper to study; **F** a claim made twice; **G** a claim expected and not found.

Below, `X_ab` is the tensor at slots `a`, `b` of the two legs; `u`, `v`, `L`, `R` are what closes them.

### Frontend

| Test | Its claim | Marks |
|---|---|---|
| ToDense `test_definition` | `X = sum_ab X_ab`, for six inputs; the dtype is kept | A1 |
| `test_boundary_legs` | `sum_ab u_a X_ab v_b` for a vector at one end, or one for each element at both | C1, E1 |
| `test_open_legs` | the array `X_ab`, with `a` or `b` or both an axis over the real slots | C3 |
| `test_refuses_a_stack_with_an_open_leg` | a stack with a leg open at either end raises | |
| `test_without_masks_every_slot_is_real` | `None` is the mask that is true everywhere | |
| `test_refuses_a_vector_of_another_width` | `len(u) != r` raises, at each end | |
| Norm `test_definition` | `norm(x) = (sum X^2)^(1/2)`, by both algorithms; the dtype is kept | A1 |
| `test_boundary_legs` | the same for closed and open legs | E1 |
| `test_without_masks_every_slot_is_real` | as above | |
| `test_accurate_under_cancellation` | `norm(A - B) = ‖A - B‖ + O(eps ‖A‖)` by default | B1, D1, E2, F1 |
| `test_accurate_at_any_scale` | `norm(s x) = s norm(x)` for `s^2` out of range | F1 |
| `test_cores_of_extreme_scale` | the norm does not change if one core is multiplied by `1e200` and the next by `1e-200` | B2, F1 |
| `test_refuses_a_vector_of_another_width` | as above | |
| Inner `test_definition` | `inner(x, y) = sum X Y`, for `x`, `y` of different widths, by both algorithms; the dtype is kept | A1 |
| `test_boundary_legs` | `sum L_ap R_bq <X_ab, Y_pq>`; and `inner(y, x)` is that with `L^T`, `R^T` | A2, C1, E1, E3 |
| `test_without_masks_every_slot_is_real` | as above, for both operands at once | G1 |
| `test_accurate_under_cancellation` | `inner(x, x) = ‖x‖² (1 + O(eps ‖A‖ / ‖x‖))` for `x = A - B` | B1, D1, E2, F1 |
| `test_cores_of_extreme_scale` | `inner(s x, y / s) = inner(x, y)` for `s = 1e200` | C2, F1 |
| `test_refuses_open_legs_with_different_real_slots` | two open legs with other real slots raise, at each end | G2 |
| `test_refuses_what_does_not_fit` | another shape, another stack, and a matrix of shape `(ry, rx)` raise | A3 |

### Backend

| Test | Its claim | Marks |
|---|---|---|
| Ut3ToDense `test_definition` | as in the frontend, every rank slot real | A1 |
| `test_boundary_legs` | `sum_ab u_a X_ab v_b`, or `X_ab` with an open leg an axis over all `r` slots | C1, E1 |
| `test_refuses_what_does_not_fit` | a vector of another width raises; so does a mode size above `N` | A3 |
| Ut3Norm `test_definition` | as in the frontend | A1 |
| `test_boundary_legs` | as in the frontend | E1 |
| `test_zero_cores` | the norm of a zero tensor is 0, and its neighbour in the stack keeps its own | |
| `test_accurate_under_cancellation` | as in the frontend | B1, D1, E2, F1 |
| `test_accurate_at_any_scale` | as in the frontend | F1 |
| `test_cores_of_extreme_scale` | as in the frontend | B2, F1 |
| `test_partial_products_out_of_range` | `norm(s x) = s norm(x)` where the product of the first two cores underflows; expected failure | |
| Ut3Inner `test_definition` | as in the frontend | A1 |
| `test_boundary_legs` | `sum L_ap R_bq <X_ab, Y_pq>` | C1, E1 |
| `test_accurate_under_cancellation` | as in the frontend | B1, D1, E2, F1 |
| `test_cores_of_extreme_scale` | as in the frontend | C2, F1 |
| `test_partial_products_out_of_range` | the same for `inner(s x, s x)`; expected failure | |
| `test_refuses_what_does_not_fit` | open legs of two widths raise; so does a matrix of shape `(ry, rx)` | A3 |

### The marks

**A. Several claims (3).**

- **A1.** The six `test_definition`: the value, and the dtype. Mild: it is one extra line, and it is what sees `ones_double`.
- **A2.** Frontend Inner `test_boundary_legs` claims the definition and the exchange of `x` and `y`. At 22 lines it is the longest test of the two files. The exchange is worth
  having: it is where `x` is the operand with the wider arrays.
- **A3.** Three `test_refuses_what_does_not_fit` hold two or three refusals each (shape, stack and matrix; vector and mode size; open legs and matrix).

**B. A correct implementation could fail it, or the claim is wider than the truth (2).** Found nowhere: equal bits, anything read from padding, a gauge, the ragged layer, the
sentence of an error. The regular expressions look for the function, the side or `shape` only.

- **B1.** The four `test_accurate_under_cancellation`. A plain contraction is a correct `inner` and fails. The test holds the default path to an accuracy that the docstrings only hint at
  ("for numerical stability", "accurate at any scale"). If it is meant as a promise, the docstrings of `norm` and `inner` are the place to state it.
- **B2.** The two `test_cores_of_extreme_scale` of the norm say "right by either algorithm, whatever the sizes of the single cores". That is false of the library today. The input
  `(1e200, 1e-200, 1)` happens to pass. In the frontend, with the cores of a random T3 multiplied by three factors that leave the norm representable:

  | Factors | Default | `use_orthogonalization=False` |
  |---|---|---|
  | `(1e-200, 1e-200, 1e300)` | 0.0 | right |
  | `(1e200, 1e200, 1e-300)` | raises `LinAlgError`, "SVD did not converge" | nan |

  The bug is known (row 6 of `dev/units/uniform_masks/tests/findings.md`). The backend file records the first row as expected failures; the second row, and its failure on the plain path too, is in
  neither file, and the frontend file mentions neither.

**C. An input that cannot show its mistake (3).** Each was tried by running.

- **C1.** "A vector for each element" is `a_C, 2 * a_C` and "a matrix for each element" is `M_C, 2 * M_C`; in the backend's `ut3_inner` it is the same matrix at both ends. The result is linear in each,
  so `(M, 2M)` and `(2M, M)` give one number: the case cannot show the two ends exchanged. With left and right exchanged wherever both are arrays, in `ut3_to_dense` and in `ut3_inner`,
  **both files stay green**. In the backend's `ut3_inner` case, using the left matrix at both ends would not show either. Two independent draws cure it. Four tests.
- **C2.** The two `test_cores_of_extreme_scale` of the inner product. The factor `1e200` is in core 0 of `x` and `1e-200` in core 1 of `y`, so the contraction reaches `1e200` and comes back, and never
  leaves the range. With the evening out of the scales removed from `inner(use_orthogonalization=False)`, **both files stay green**.
- **C3.** Frontend `test_open_legs` is there for gaps in the real slots, and does not assert them. At its seed both legs have gaps. Of 2000 seeds, the left leg is a prefix in 9 % and both legs in 0.9 %.
  With the seed moved, `open_prefix` went unseen at 1 of 20 seeds. The other random inputs assert nothing of what they are there for either.

**D. A bound that the test proves for itself (1).**

- **D1.** Under cancellation the default path has error `O(eps ‖A‖)`, the root of `<x, x>` has `O(sqrt(eps) ‖A‖)`. The argument holds, and the second half is given in the docstrings; the first is only
  stated (it is the backward stability of the SVD sweep). Tried: `norm(A - A + 1e-8 E)` for 300 random `A`, `E` had error at most 3.4 `eps ‖A‖`. On the test's own input the ratio to the right value is:

  | `delta` | `norm`, default | `norm`, plain | `inner(x, x)`, default | `inner(x, x)`, plain |
  |---|---|---|---|---|
  | 1e-8 | 1 - 4e-9 | 1.05 | 1 - 8e-9 | -1.1 |
  | 1e-10 (the test) | 1 + 8e-8 | 105 | 1 + 2e-7 | 11102 |
  | 1e-12 | 1 + 7e-5 | 10537 | 1 + 1e-4 | 1.1e8 |

  So the tolerance 1e-4 has room at `1e-10`, and the plain path fails there by far.

**E. A helper to study (3).**

- **E1.** `dense` (7 lines, in both files) calls itself, once for each open leg, on unit vectors. It is right. But it is the third dense function in reach, beside `ref.dense` and `ref.dense_element`, and it differs from
  them in what an open leg is: all `r` slots, zeros where not real. The frontend's `test_boundary_legs` of `to_dense` uses it where no leg is open and `ref.dense` would do.
- **E2.** `nearly_cancelling` (7 lines, in both files): the tensor has to be worked out from the block layout. The docstring says what it is, and it is so.
- **E3.** Frontend Inner `test_boundary_legs` builds the masks of `y` by hand, with `np.pad` over three axes. `ref.with_legs_of(y_masks, x_masks)` is that, in one call.

**F. A claim made twice (1).**

- **F1.** The five tests of accuracy and scale stand in both files, on the same inputs, with their own copies of `nearly_cancelling` and `scaled`. What they test is the backend's algorithm; the frontend passes it
  masked arrays. `norm_overflow` and `zipper_not_evened` were seen by both files, by the same tests. The backend's copies would be enough.

**G. A claim expected and not found (8).** The first six are the faults that nothing saw. For the last two the library was tried and is right.

- **G1.** `inner` with `None` for one operand and masks for the other.
- **G2.** The refusal of open legs that differ in a later element of a stack.
- **G3.** A matrix between two legs of one width, at the left end.
- **G4.** One mode with boundary arguments; for `inner`, a matrix at both ends.
- **G5.** A mode that fills the stored width beside one that does not.
- **G6.** A vector or a matrix for each element of a stack with two axes.
- **G7.** An open leg of rank 0 (`to_dense` gives shape `(0, 4, 5, 6)`), and `to_dense(x, None, 'open')`.
- **G8.** Masks that do not fit `x`: another stack, another width (`ValueError`), and an unknown word for a boundary (`TypeError`).

### Lines

| File | Helpers | Test classes | Tests | Whole file |
|---|---|---|---|---|
| frontend | 22 | 192 | 20 | 263 |
| backend | 26 | 153 | 16 | 230 |

The helpers `is_open`, `dense`, `dense_norm`, `nearly_cancelling` and `scaled`, 22 lines, stand in both files, nearly word for word. The tables of inputs are 9 lines (frontend) and 7 (backend).
