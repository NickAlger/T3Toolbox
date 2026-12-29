# `project_ambient` and `transport`: a check of the tests

Checked: `tests/uniform/test_project_ambient_transport.py` (frontend, 20 tests) and `tests/uniform/test_backend_project_ambient_transport.py` (backend, 9 tests).

- 28 faults were planted, chosen before the tests were read. The frontend file sees 24, the backend file 13. **Four are seen by neither.**
- **The input of the two tied tests is not a point.** The library is right at real points, but another correct implementation would fail these tests (mark B1).
- On the unchanged library both files pass, at their own seeds and at 20 others (100 to 119).

`P` is the orthogonal projection onto the tangent space at the frame. "Project" is `project_ambient` and its backend function.

## 1. The faults

Each is an edit of a copy of `t3toolbox/`. For each I checked, against a dense projection of my own (an SVD basis of the tangent space), that it changes a
result or a refusal on a valid input. All but two leave a plain input right (no stack, no matrices). The two are `gauge_left_unmasked`, right where the
padding is zero, and `transport_leg_widths_swapped`, right where the new frame has `rL = rR`. The library's own constructors give both.

Where: U `utv_operations.py`, K `ut3_masking.py`, O `ufv_operations.py` (backend); M `uniform/manifold.py` (frontend).

| Fault | What is wrong | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `slots_common_width` | the legs are compared only up to the narrower width | K | **not seen** | **not seen** |
| `one_matrix_no_check` | a matrix at one end also drops the check of the open leg at the other | U | **not seen** | **not seen** |
| `matrix_keeps_dtype` | a boundary matrix keeps its own precision, and the result takes it | U | **not seen** | **not seen** |
| `transport_one_K_axis` | `K_G` is taken to have one axis | U | **not seen** | **not seen** |
| `stack_matrix_first` | of a matrix for each stack element, the first is used for all | U | seen | seen |
| `swap_equal_matrices` | left and right matrix exchanged if their shapes agree | U | seen, by transport's `test_every_slot_real` only | not seen |
| `matrix_leg_unmasked` | right leg of `z` not masked if a matrix is given | U | seen | seen |
| `up_core_unmasked` | up core not masked; shows only with a matrix | U | seen | seen |
| `wider_mode_axis_refused` | `z` with a wider mode axis than the frame is refused | U | seen | seen |
| `open_wider_frame_refused` | an open leg fails if the frame's is stored wider | U | seen | seen |
| `one_mode_ignores_matrix` | for `d = 1` the matrices are ignored | U | seen, by transport only | not seen |
| `one_for_all_refused` | `z` with a stack axis of size 1 is refused | U | seen | seen |
| `zero_tensor_nan` | cores divided by their size: nan at rank zero | U | seen | not seen |
| `zero_tangent_nan` | the same in transport, for the zero vector | U | seen | not seen |
| `gauge_left_unmasked` | left cores not masked in the gauge step | U | seen | seen |
| `not_gauged` | the tensor is right, `H` is not gauged | U | seen | seen |
| `open_start_double` | an open leg starts the sweep in double precision | U | seen | not seen |
| `slots_first_element` | only the first stack element's legs are compared | K | seen | not seen |
| `slots_count_only` | legs with equally many real slots pass | K | seen | seen |
| `slots_safe_mode_only` | legs are not compared in unsafe mode | K | seen | not seen |
| `transport_right_unchecked` | transport does not compare the right legs | U | seen | seen |
| `transport_masks_swapped` | the new frame's masks used for the old one if all widths agree | U | seen, not by `test_definition` | seen, by `test_tied` only |
| `transport_down_for_up` | down mask used for the up mask if the widths agree | U | seen | seen |
| `transport_leg_widths_swapped` | `rL` and `rR` of the new frame exchanged | U | seen | seen |
| `orthonormal_first_element` | only the first stack element is checked to be orthonormal | O | seen | not its subject |
| `orthonormal_right_unchecked` | the right cores are not checked | O | seen | not its subject |
| `mode_sizes_not_compared` | mode sizes of `z` and the frame not compared | M | seen | not its subject |
| `transport_old_must_be_orthonormal` | transport also asks it of the old frame | M | seen | not its subject |

### The four that no test saw

They stay unseen at three more seeds. The lines below use the frontend file's own helpers and run at `default_rng(0)`.

```python
legs = two_legs(rng); frame, masks = frame_with_legs(rng, legs)              # rL = 4, rR = 5
norm = lambda w: np.linalg.norm(ref.dense_tangent_element(w, masks, (), 'open', 'open'))
```

**`slots_common_width`.** A real slot of `z` beyond the frame's width.

```python
z, z_masks = t3_with_legs(rng, legs, r=7); mr = z_masks.tt_edge_mask.copy(); mr[0, 6] = True
norm(ut3.MANIFOLD.project_ambient(frame, z, masks, ut3.UT3Masks(z_masks.tucker_edge_mask, mr)))
# right: ValueError, the left legs differ at slot 6          faulty: 67.537
```

**`one_matrix_no_check`.** The left leg does not fit and is open; the right end has a matrix.

```python
z, z_masks = t3_with_legs(rng, legs, r=7); mr = z_masks.tt_edge_mask.copy(); mr[0] = np.roll(mr[0], 1)
norm(ut3.MANIFOLD.project_ambient(frame, z, masks, ut3.UT3Masks(z_masks.tucker_edge_mask, mr), right_boundary=rng.standard_normal((5, 7))))
# right: ValueError, the left legs do not fit                faulty: 173.96
```

**`matrix_keeps_dtype`.** Frame and `z` in single precision, a matrix in double, which is what `np.eye` or `standard_normal` gives.

```python
f32 = ut3.UT3FrameSupercores(*(S.astype(np.float32) for S in frame.supercores), SHAPE)
z, z_masks = t3_with_legs(rng, legs, dtype=np.float32)
[a.dtype.name for a in ut3.MANIFOLD.project_ambient(f32, z, masks, z_masks, left_boundary=rng.standard_normal((4, 6))).coordinates]
# today: ['float32', 'float32']                              faulty: ['float64', 'float64']
```

That the matrix does not set the precision is what the code does; no signature or docstring says it. If it is not meant, this is no fault.

**`transport_one_K_axis`.** Vectors in a stack with two axes.

```python
old, old_masks = frame_with_legs(rng, legs); v = ref.random_tangent(rng, old, old_masks, (2, 3))
ut3.MANIFOLD.transport(v, frame, old_masks, masks).stack_shape
# right: (2, 3)                                              faulty: ValueError
```

Each needs one more case in a test that exists: `mr[0, 6] = True` and "left misfit beside a right matrix" in the refusals, a matrix in
`test_single_precision`, and `K_G = (2, 3)` in transport's `test_definition`.

### The backend file alone

It misses 15: the four above, four that are not its subject, `slots_safe_mode_only`, which it could see only by also calling in unsafe mode, and six in the
backend's own code: `swap_equal_matrices`, `slots_first_element`, `one_mode_ignores_matrix`, `zero_tensor_nan`, `zero_tangent_nan`, `open_start_double`.
The frontend file catches these six. They matter only if the backend file is to stand by itself.

## 2. The reading

Marks: **A** several claims; **B** a correct implementation could fail it; **C** an input that cannot show a mistake; **D** an argument the test makes for
itself; **E** a helper to study; **F** a claim made twice. What is missing is listed at the end.

### Frontend

| Test | Its claim | Marks |
|---|---|---|
| Project `test_definition` | `<Z - PZ, V> = 0` for `V` tangent, over `K + C`, for three pairs of widths; the result is at the frame given | B3, D1 |
| `test_gauged` | `V_i D_i^T = 0`; `L_i^T H_i = 0` for `i < d-1` | |
| `test_boundary_matrices` | the same, with `Z = A[a,:] z B[b,:]^T` for matrices at both ends or one, one for all or one for each | E3 |
| `test_one_tensor_for_many_frames` | `w[k, c1, c2] = P[c1, c2] z[k, 0, c2]` | |
| `test_every_slot_real` | `None` is the mask that is true everywhere, for each of the two | |
| `test_one_mode` | the definition for `d = 1` | C3 |
| `test_rank_zero` | the definition where `nU_1 = 0`; and `P 0 = 0` | A1, D3 |
| `test_single_precision` | float32 in, float32 out; and the definition to 1e-4 | A2, C2 |
| `test_refuses_a_frame_that_is_not_orthonormal` | one spoiled core of `D, U, L, R` in one element raises in safe mode, and not in unsafe | |
| `test_refuses_what_does_not_fit` | six misfits raise, in both modes | A3, C1 |
| Transport `test_definition` | `<Z_v - W, U> = 0` for `U` tangent at the new frame; the stack may split otherwise | B3, C4, D1 |
| `test_new_frame_with_more_stack_axes` | the same for `C = K_G + C_G`; an expected failure | |
| `test_gauged` | as above | |
| `test_every_slot_real` | as above | |
| `test_one_mode` | the definition for `d = 1` | |
| `test_zero_vector` | `P 0 = 0` in a stack; the vector beside it is not sent to 0 | C5 |
| `test_single_precision` | as above | A2 |
| `test_refuses_a_new_frame_that_is_not_orthonormal` | as above | |
| `test_refuses_what_does_not_fit` | three misfits raise, in both modes | C1 |
| `test_refuses_a_covector` | a covector is a `TypeError` | |

### Backend

| Test | Its claim | Marks |
|---|---|---|
| Project `test_definition` | `<Z - PZ, V> = 0`, and the result is gauged | A4, D1, F |
| `test_boundary_matrices` | the same with a left matrix for all and a right one for each | E3, F |
| `test_one_tensor_for_many_frames` | `w[k, c] = P[c] z[k, 0]` | F |
| `test_tied` | `PZ` is in `{V_i = S_i^T E}`, is gauged, and `<Z - PZ, V> = 0` for `V` in that space | A5, B1, D2, E1, E2 |
| `test_refuses_what_does_not_fit` | four misfits raise; the error starts with the function or `who` | B2, C1, F |
| Transport `test_definition` | as in the frontend, and the result is gauged | A4, C4, D1, F |
| `test_new_frame_with_more_stack_axes` | as in the frontend; an expected failure | F |
| `test_tied` | as `test_tied` above, for the tensor of `v` | A5, B1, D2, E1, E2 |
| `test_refuses_legs_that_do_not_fit` | two misfits raise; the error starts with the function or `who` | B2, C1, F |

### The marks

**A. Several claims** (8 tests)

- A1. `test_rank_zero` has two inputs and two claims: a frame with an edge of rank zero, and a tensor of rank zero.
- A2. `test_single_precision` (two): the docstring states the precision only; the test also checks the definition. Its `rtol=1e-4` is the default of
  `assert_close` for float32, so the `rtol` parameter of `assert_is_projection` can go.
- A3. Six refusals in one test. It reads as a table, and each row is refused by the check it is there for (I read the messages).
- A4. The two backend `test_definition` also assert the gauge, which their docstrings do not say.
- A5. The two `test_tied`: tied, gauged, orthogonal. The first and the last are the definition; the gauge is a second claim, and the docstring of
  transport's does not say it.

**B. A correct implementation could fail it** (6 tests)

- **B1. The two `test_tied`: the main finding.** At a point, the up core spans its center, `Hc_i = U_i S_i`, and then two descriptions of the tied vectors
  agree: `V_i = S_i^T E`, and the derivative along the shared factor, `sum_i L..L (Hc_i, E) R..R`, both with `H` free. `tied_point` draws the centers at
  random, so 78% to 96% of `Hc_i` (in norm) lies outside the span of `U_i`, and the two spaces differ. An implementation that works from `Hc_i` directly is
  right at every point and fails here. I compared the library with the projection onto the second space:

  | Input | `‖W - P‖ / ‖P‖`, 6 seeds (3 for the last), 2 stack elements |
  |---|---|
  | `tied_point`, as in the test | 0.12 to 1.1 |
  | the same with `Hc_i = U_i S_i` | 1e-15 to 5e-14 |
  | a point from `ut3.shared(ut3.MANIFOLD, ...).base_point` | 5e-15 to 1e-13 |

  So the library is right. The repair is in the input: draw `S^T` at the real slots, and make the centers `einsum('...aib,...ij->...ajb', U * real_U, St)`.
- B2. The two backend refusals ask with `^` that the message *begins* with the name. That it names the function or the caller is the contract; the place is wording.
- B3. `assertIs(w.frame, frame)` in the two frontend definitions asks for the same object. A result that holds an equal copy would be as correct. Minor.

No test reads padding, compares bits, or compares with the ragged layer.

**C. An input that cannot show a mistake** (9 tests)

- C1. The four refusals of legs. `np.roll` by one moves the slots of a leg of 3 (4) by one place, so they stay within 4 (5) slots, the frame's width. A slot
  that the other leg does not store never occurs: `slots_common_width`.
- C2. Project's `test_single_precision` has open legs only: `matrix_keeps_dtype`.
- C3. Project's `test_one_mode` has open legs only. A mistake with matrices at `d = 1` shows in transport's test, which then blames transport.
- C4. The two transport definitions have `K_G` of zero or one axis: `transport_one_K_axis`.
- C5. `test_zero_vector` asks of the second vector only that it exceeds 1e-3, not that it is right. The definition would say it, in one line.

In transport's `test_definition` all widths differ between the frames, so masks exchanged between frames of equal widths cannot show there. Other tests
have equal widths and random masks, and see it.

**D. Arguments the tests make for themselves**

- D1. One random `V` is enough. It holds: the map from coordinates to tangent vectors is linear and onto, so `V` has a density on the space, and a proper
  subspace has probability zero.
- D2. The tied space is `{V_i = S_i^T E}`. It holds at a point, and not for the input of the test: B1. The count beside it holds: 6 rows of `S^T` against at
  most 4 columns, so tied is a real condition.
- D3. An orthonormal frame stays orthonormal if the up mask of a mode is cleared. It holds: it removes columns of `U_1`, and no other core has that edge.

**E. Helpers to study**

- E1. `tied_point` (18 lines) redraws masks, redraws a frame, copies a factor and builds `S^T`.
- E2. `assert_tied` (8 lines) stacks blocks through two masks and solves a least squares problem.
- E3. `closed`, the function inside `test_boundary_matrices` (both files): the frame's slots by `s[1:]`, those of `z` by `s`, and an index with `np.ix_` and a
  transpose. In the frontend it also branches on the form of each boundary. It is right.

**F. Claims made twice.** None within a file. Between the files nine: for project the definition, gauge, matrices, one tensor for many frames and
refusals; for transport the definition, gauge, more stack axes and refusals. The guidance page asks for tests of both layers, so this is by design.

**Expected and not found**

- a real slot beyond the other leg's width; a misfit at an open leg beside a matrix at the other end;
- a boundary matrix in single precision; `K_G` with two axes;
- stacks that do not fit are refused, for `z` or for a boundary matrix;
- a `z` with an axis of size 1 together with a matrix for each stack element. The library is right here (error 4e-16);
- in the backend, a frame that is not orthonormal is computed with and not refused.

**On the expected failure.** The two tests hold what they say: with the comparison of the legs taken out of `utv_transport`, both pass. I met the same failure
independently, before reading the tests. `expectedFailure` accepts any error, so until the repair they would not notice another fault.

### Lines of helpers and of tests

Lines that are not blank, docstrings included.

| File | Helpers | Tests | |
|---|---|---|---|
| frontend | 40 | 232 | |
| backend | 74 | 109 | 32 of the 74 serve the two tied tests, which have 23 |

`two_legs`, `with_leg`, `t3_with_legs` and `frame_with_legs`, 20 lines, are the same in both files.
