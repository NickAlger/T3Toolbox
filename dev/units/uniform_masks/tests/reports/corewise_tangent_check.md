# A check of the tests of the derivative of sampling in the cores

Tests: `tests/uniform/test_corewise_tangent.py` (25, "the frontend file") and `tests/uniform/test_backend_corewise_tangent.py` (18, "the backend file").

**In short.** 29 faults were planted before the tests were opened; one was seen by neither file: an index below `-N[i]` that is no longer refused. The backend file missed one more, of the same kind (`f07`). The reading found two more gaps, both in messages, and one refusal whose input shows its mistake only for some draws of the generator. No claim is wrong, and both files pass unchanged at six other seeds.

# 1. The faults

Each fault was first shown to change a value, or to lose a refusal, on a valid input. The right values there came from a definition of my own (a product of polynomial matrices, one core replaced at a time), which the unchanged library met in every case tried.

"yes, 35" is the number of failures, tests and subtests together. "not reached": the edit is in frontend code or in the masking, which the backend functions do not call.

| | The fault | Where (`uniform/` or `backend/`) | Frontend file | Backend file |
|---|---|---|---|---|
| f01 | dG goes in with its junk; only dB is masked | `_masked_at` in `uniform/corewise_vectors.py` | yes, 119 | not reached |
| f02 | entries alone passes the vector unmasked | `entries_corewise_tangent` in `uniform/corewise_vectors.py` | yes, 35 | not reached |
| f03 | the vector is masked at every base point with the masks of the first | `_masked_at` in `uniform/corewise_vectors.py` | yes, 79 | not reached |
| f04 | entries reads the index by the padded width, not the mode sizes | `entries_corewise_tangent` in `uniform/corewise_vectors.py` | yes, 2 | not reached |
| f05 | probe no longer refuses an open right leg | `probe_corewise_tangent` in `uniform/corewise_vectors.py` | yes, 1 | not reached |
| f06 | an index below -N[i] is not refused | `uniform_index` in `sampling/sampling_variables.py` | **no** | **no** |
| f07 | the range of the index is checked for the first sample only | `uniform_index` in `sampling/sampling_variables.py` | yes, 1 | **no** |
| f08 | apply does not compare the mode sizes of ww with those of x | `apply_corewise_tangent` in `uniform/corewise_vectors.py` | yes, 1 | not reached |
| f09 | entries does not compare the shape of v with that of x | `entries_corewise_tangent` in `uniform/corewise_vectors.py` | yes, 1 | not reached |
| f10 | an edge with no real slot is read as one whose every slot is real | `ut3_apply_masks` in `algebra/ut3_masking.py` | yes, 6 | not reached |
| f11 | the junk of dB beyond the mode sizes is left in | `_masked_at` in `uniform/corewise_vectors.py` | yes, 77 | not reached |
| f12 | masks=None: the vector keeps only slot 0 of the two end legs | `_masked_at` in `uniform/corewise_vectors.py` | yes, 3 | not reached |
| f13 | a single index, W = (), gives a value with an extra axis of 1 | `entries_corewise_tangent` in `uniform/corewise_vectors.py` | yes, 4 | not reached |
| e14 | apply and entries ignore the dot part of incoming_right | `_closure_facts` in `sampling/sampling_variables.py` | yes, 18 | yes, 18 |
| e15 | the dot part of incoming_left is ignored | `sampling_variables` in `sampling/sampling_variables.py` | yes, 28 | yes, 28 |
| e16 | probe ignores the dot part of incoming_right | `sampling_variables` in `sampling/sampling_variables.py` | yes, 10 | yes, 10 |
| e17 | a message with no plain part is read as if that part were ones | `_message_part` in `sampling/sampling_variables.py` | yes, 36 | yes, 36 |
| e18 | a dot part is read as the first of its K vectors, for all | `_message_part` in `sampling/sampling_variables.py` | yes, 31 | yes, 31 |
| e19 | the direction's Tucker core meets the input jet at slot 0 only | `xi_dot_step` in `sampling/sampling_steps.py` | yes, 37 | yes, 56 |
| e20 | the direction's Tucker core loses the second jet axis of the input | `xi_dot_step` in `sampling/sampling_steps.py` | yes, 6 | yes, 6 |
| e21 | the right message's dot part meets the plain left side at jet slot 0 only | `close_moving_step` in `sampling/sampling_steps.py` | yes, 2 | yes, 2 |
| e22 | a right vector for each sample is laid along K, not W | `_placed` in `sampling/sampling_steps.py` | yes, 10 | yes, 24 |
| e23 | a left vector for each sample and base point is that of the first base point | `_boundary_vector` in `sampling/sampling_variables.py` | yes, 11 | yes, 18 |
| e24 | with both legs open the two leg axes come out swapped | `_legs_out` in `sampling/sampling_variables.py` | yes, 2 | yes, 12 |
| e25 | the open left leg stays before K + C | `_legs_out` in `sampling/sampling_variables.py` | yes, 15 | yes, 27 |
| e26 | two sample axes of an index come out reversed | `xi_gather_step` in `sampling/sampling_steps.py` | yes, 6 | yes, 14 |
| e27 | the stacks K and C of dB are read in the other order | `xi_dot_step` in `sampling/sampling_steps.py` | yes, 48 | yes, 59 |
| e28 | one mode: the left sides lose their mode axis | `_run` in `sampling/sampling_variables.py` | yes, 12 | yes, 21 |
| b29 | entries passes the two ends the wrong way round | `ut3_entries_corewise_tangent` in `sampling/ut3_sampling.py` | yes, 32 | yes, 39 |

`f07` is missed by the backend file for the reason `f06` is: on a backend call numpy itself refuses an index past the stored width, so only one that is too small, in a sample after the first, shows it.
`f05` was seen although at the widths of the test (`r = 5`, largest mode 6) the faulty function still raises, a `ValueError` from `PackedVectors`: the test asks for the `TypeError`. With `r` at least the largest mode it returns a wrong `PackedVectors`.

## Not seen: f06, an index below `-N[i]`

```python
np.random.seed(0)
x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)); v = ut3.COREWISE.randn(x, masks)
ut3.entries_corewise_tangent(x, np.array([0, 0, -7]), v, masks)                  # mode 2 has size 6
ut3_entries_corewise_tangent(x.supercores, np.array([0, 0, -7]), v.coordinates)  # the same, backend
# the faulty copy, both:  4.8965..., the value at (0, 0, 5)
# right:                  IndexError, "index -7 is out of range for mode 2 of size 6"
```

Both files try an index that is too large, and none that is too small. One more row in `of_index` in each file would do. `uniform_index` is shared with `entries` and its transpose, so another file may hold it; I looked only at these two.

## Planted after the reading

These two are not in the count. They were planted to see whether a gap noticed in the reading (part 2, G2 and G3) is one. Neither file saw either.

| | The fault | Where | Frontend file | Backend file |
|---|---|---|---|---|
| g2 | one mode: the `dot` part of a message is dropped where a sweep starts (for `apply` and `entries` only the left one) | `_run` in `sampling/sampling_variables.py` | **no** | **no** |
| g3 | a message with a `plain` part alone is read as a constant vector: its higher Taylor coefficients are lost | `_message_part` in `sampling/sampling_variables.py` | **no** | **no** |

```python
rng = np.random.default_rng(0)
def T3(d, r, N=3, n=2): return ut3.UT3Supercores(rng.standard_normal((d, n, N)), rng.standard_normal((d, r, n, r)), (N,) * d)
def vec(x): return ut3.UT3CorewiseTangentSupercores(tuple(rng.standard_normal(A.shape) for A in x.supercores), x.shape)

# g2: one mode, whose matrix is A and moves along dA. The derivative of a A 1 is (a dA + da A) 1
x = T3(1, 2); v, w, a, da = vec(x), rng.standard_normal((1, 3)), rng.standard_normal(2), rng.standard_normal(2)
ut3.apply_corewise_tangent(x, ut3.PackedVectors(w, x.shape), v, None, incoming_left=BoundaryMessage(a, dot=da))
# g2: -0.899     right: -0.845

# g3: constant vectors, and the message a[0] + a[1] t. J v is linear in the message, so its coefficients are J v closed by a[0], and by a[1]
x = T3(2, 2); v, w, a = vec(x), rng.standard_normal((2, 1, 3)), rng.standard_normal((2, 2))
ut3.apply_corewise_tangent(x, ut3.PackedVectors(w, x.shape), v, None, (1,), BoundaryMessage(a))
# g3: [-2.808, 0]     right: [-2.808, 19.591]
```

# 2. The reading

`S` is the entries, `apply` or `probe`, of the tensor closed by `a` on the left and `b` on the right. `J v` is the sum over the `2 d` cores of `S` with that core replaced by its direction. `s = k + c` is a place in the stack `K + C`. The marks are explained below the table.

| Test | In | Its claim | Marks |
|---|---|---|---|
| `test_definition` | all three, both files | `(J v)_s = sum_j S(x_c, core j replaced by that of v_s)`, for nine inputs (seven in the backend file), and the shape of the result | |
| `test_jets` | `apply`, `probe`, both files | the same for each coefficient `t^m`, `m <= order`, where `w_i(t)` is a polynomial | |
| `test_without_masks_every_slot_is_real` | all three, frontend | with `masks=None`, the same at the whole arrays | |
| `test_negative_coordinates_...` | `entries`, both files | `J v` at `i - N_i` is `J v` at `i` (backend: `i - N`) | |
| `test_boundary_vectors` | all three, frontend | `a J b`, for `a`, `b` one vector for all, or one for each `(w, c)` | E: `apply`, `probe` |
| `test_open_legs`, `test_open_left_leg` | all three, frontend | an open leg gives `J v` with that leg as an axis, compared at its real slots | |
| `test_boundary_legs` | all three, backend | the two rows above in one: `J v` for each way to close or open the legs | E: `apply`, `probe` |
| `test_messages` | all three, both files | for a chain `X M Y`: `(X M Y)' = X M' Y + X' M Y + X M Y'`, where `M` is given `X, X'` and `Y, Y'` | D, H |
| `test_a_message_with_one_part` | all three, both files | (i) given `a` alone, `a J`; (ii) given `da` alone, `da S` | A |
| `test_refuses_an_open_right_leg` | `probe`, frontend | a limitation: `incoming_right='open'` raises | |
| `test_refuses_what_does_not_fit` | all three, both files | each argument wrong in one respect raises, and is named | B: all but frontend `entries`; C: frontend `entries` |

| Mark | Tests | |
|---|---|---|
| A. several claims | 6 | `test_a_message_with_one_part` |
| B. a correct implementation could fail it | 5 | `test_refuses_what_does_not_fit`: which argument is named |
| C. an input that may not show its mistake | 1 | `TestEntriesCorewiseTangent.test_refuses_what_does_not_fit`: the index out of range |
| D. an identity the test proves for itself | 6 | `test_messages`; the argument holds |
| E. a docstring that misleads | 4 | "the same at every s" |
| F. a claim made twice | 0 | |
| G. a claim expected and not found | 3 | an index too small; a message at one mode; one part alone, with jets |
| H. a helper to study | 6 | `cut_in_three`, one in each file, used by `test_messages` |

**A. Two claims in one test.** (i) says that a plain part is a vector that stays, (ii) that `S` is linear in what closes a leg. Each fits in a line, and the subtests do not say which failed. The two share their inputs, so splitting them costs some lines; it is a mild mark.

**B. Which argument is named.** Two misfits are a disagreement between two arguments, and the test asks for one of the two by name:

- "fewer axes than the order" (`apply` and `probe`, both files): `order=(1, 1)` is what was changed, and the refusal is asked to name `ww`. A correct refusal could name `order`.
- "cores of other modes" (all three, backend file): `tt_supercore` is asked for; `tucker_supercore` would be as right. Today's message has both names.

**C. The index out of range (frontend).** The index tried is `x.shape[2] = 6`, in the largest mode. `random_t3` draws the stored width as 6 or 7. At 6 the index is also past the end of the array, so numpy refuses it and a missing check of the mode sizes does not show. At the seed of the file the width is 7. At six other seeds it was 6 three times, and there `f07` passed unseen, and `f04` was seen by one test fewer. An index 4 in mode 0 is past the mode and inside the array for either width.

**D. The chain cut in three.** The identity is the product rule for `X M Y`, with `X` and `Y` matrices over the cut bonds. With jets it holds for the truncated coefficients as well, since coefficient `m` of a product needs only the coefficients up to `m` of its factors, and the messages carry all of those. For `probe` the outer pieces are contracted in all their modes, which is right for the probes at the two middle modes, the only ones compared. The module docstring gives the rule for one leg; the cut itself is explained only by the helper's code. The values sent and the value expected all come from the dense definitions, so nothing circular.

**E. "Are the same at every s".** In the docstrings of `test_boundary_vectors` and `test_boundary_legs` for `apply` and `probe`, `s` is the variable of the polynomial. In the lines below it, `s` runs over the stack, where the vectors are not the same. "Constant in the jet variables" would say it.

**G. Expected and not found.**

1. An index below `-N[i]` is refused (`f06`).
2. A message at a chain of one mode. One mode is tried with vectors, and messages with two and three modes; the engine takes a path of its own for `d = 1` (`g2`).
3. A message with one part alone, with jets. Without jets a plain part has the shape and the meaning of a vector for each sample and point, which other tests cover. Its own content is that it may be a polynomial (`g3`).

Also not tried: `masks=None` with a stack. I found no plausible fault there that changes a result.

**H. `cut_in_three`.** It has the slicing of cores, masks, sample and directions, the open legs of the outer pieces, `apply` in the place of `probe`, and the filling of real slots. I had to work it out on paper before I could follow `test_messages`. It also sends `tilde=plain`, which is a claim (a part that is not needed is not read) that only a comment in the helper mentions.

## Lines

Without blank lines, the module docstrings and the imports.

| File | Helpers | Tables of cases | Tests |
|---|---|---|---|
| frontend | 86 | 25 | 249 |
| backend | 65 | 31 | 173 |

`cut_in_three` and `misfits` are over half of the helper lines in each file (49 of 86, 40 of 65).
