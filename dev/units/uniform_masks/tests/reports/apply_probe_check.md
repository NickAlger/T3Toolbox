# `apply` and `probe`: a check of the new tests

Checked: `tests/uniform/test_apply_probe.py` (15 tests) and `tests/uniform/test_backend_apply_probe.py` (10 tests).

- **Faults:** 34 planted, 9 seen by no test. Six of the nine are in what both layers share, three in the frontend alone.
- **Reading:** no claim that a correct implementation could fail. Four inputs cannot show a mistake they stand near, and seven claims are missing.
- **The library:** it was right on every input of this check, the missing ones included. All 25 tests pass, also at four other sets of seeds.
- **Most of the gaps close with small changes to inputs that exist:** see "What would close the gaps".

## 1. The faults

The faults were chosen before the tests were opened. Each is an edit in its own copy of the package, and each changes a result or a refusal on a valid
input. "-" means that the file cannot reach the fault: the backend has no masks and no mode sizes.

"Engine" is `backend/sampling/sampling_variables.py`, "steps" is `sampling_steps.py` beside it, "backend" is `ut3_sampling.py` there, and "masking" is
`backend/algebra/ut3_masking.py`.

| Fault | What is wrong | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `apply_right_end_mask` | the mask of the right leg is ignored in `apply` | frontend | seen | - |
| `probe_left_end_mask` | the mask of the left leg is ignored in `probe` | frontend | seen | - |
| `masks_first_of_stack` | with two stack axes, the bond masks of the first element along axis 0 serve all | masking | seen | - |
| `mode_padding` | slots past a mode's size are read when the largest mode fills the width | masking | seen | - |
| `masks_none` | with `masks=None`, slots past a mode's size are read | frontend | seen | - |
| `rank_zero` | a bond with no real slot is taken as all real | frontend | seen | - |
| `rank_zero_tucker` | a Tucker edge with no real slot is taken as all real | frontend | **not seen** | - |
| `probe_sizes_N` | the result of `probe` has the mode sizes `(N, ..., N)` | frontend | seen | - |
| `probe_open_right` | `probe` no longer refuses an open right leg itself | frontend | seen | - |
| `apply_sizes` | `apply` does not compare the mode sizes of `ww` with those of `x` | frontend | seen | - |
| `probe_sizes_first_mode` | `probe` compares only the size of mode 0 | frontend | seen | - |
| `apply_masks_stack` | `apply` does not check the masks against `x` | frontend | **not seen** | - |
| `probe_masks_default` | `probe` may be called without `masks` | frontend | **not seen** | - |
| `open_legs_swapped_apply` | with both legs open, the two leg axes are swapped | engine | seen | seen |
| `open_legs_swapped_probe` | the same for the probes | engine | - | seen |
| `open_with_jets` | an open leg is put in place without counting the jet axes | engine | seen | seen |
| `open_with_sample_vector` | one leg open: the other leg's vector of sample 0 serves all samples | engine | seen | seen |
| `vector_first_of_stack` | with two stack axes, boundary vectors are read at index 0 of the last | engine | seen | seen |
| `vector_first_of_samples` | with two sample axes, boundary vectors are read at index 0 of the second | engine | **not seen** | **not seen** |
| `jets_leaf_first_order` | every jet axis of the vectors is cut at the order of the first variable | steps | **not seen** | **not seen** |
| `jets_over_degree` | vectors with more jet slots than the order are refused | steps | seen | seen |
| `jets_factorial_apply` | derivatives are returned, not Taylor coefficients | backend | seen | seen |
| `jets_factorial_probe` | the same for the probes | backend | seen | seen |
| `jets_total_degree` | mixed coefficients above the total degree `max(order)` are zero | backend | seen | seen |
| `jets_square_transposed` | two jet axes of one size are swapped in `ww` (`probe`) | backend | seen | seen |
| `message_jets_left` | only the constant coefficient of a left message is read | steps | seen | seen |
| `message_jets_right_apply` | the same for a right message in `apply` | steps | seen | seen |
| `message_without_plain` | an empty message counts as ones, not zero | engine | seen | seen |
| `message_shape_check` | a message is checked by its number of axes and its last axis only | engine | **not seen** | **not seen** |
| `width_check_right` | the width of the right boundary vector is not checked | engine | seen | seen |
| `one_mode_left` | with one mode, the left leg is closed with ones whatever is given | engine | **not seen** | **not seen** |
| `one_mode_right` | the same for the right leg (`probe`) | engine | **not seen** | **not seen** |
| `samples_and_stack_swapped` | `W` and `C` are swapped in the result of `apply` when each has one axis | backend | seen | seen |
| `order_zero_axis` | `apply` with `order=(0,)` drops the jet axis | backend | **not seen** | **not seen** |

### The nine that no test saw

The numbers are from one script, on the original package and on the faulty copy. It starts with:

```python
x, m = ref.random_t3(rng)                       # d = 3, no stack
s, ms = ref.random_t3(rng, stack=(2,))
V = lambda x, *lead: ut3.PackedVectors(rng.standard_normal((x.d,) + lead + (x.N,)), x.shape)
```

| Fault | Input | Faulty copy | Right |
|---|---|---|---|
| `one_mode_left` | `o, mo = ref.random_t3(rng, shape=(4,))`, `a` a vector `(r,)`: `ut3.apply(o, V(o, 2), mo, incoming_left=a, incoming_right=a)` | `[10.14, 1.37]` | `[0.4807, 0.2779]` |
| `one_mode_right` | the same with `ut3.probe`, first entries | `3.39, 2.01, 1.51` | `0.3256, 2.6374, 3.1665` |
| `vector_first_of_samples` | `ut3.apply(x, V(x, 2, 2), m, incoming_left=b)[:, 1]`, `b` of shape `(2, 2, r)` | `[0.0901, 0.5500]` | `[0.0640, 0.8616]` |
| `jets_leaf_first_order` | `ut3.apply(x, V(x, 2, 3, 1), m, order=(1, 2))[0, 2]` | `5.2585` | `2.9649` |
| `order_zero_axis` | `ut3.apply(x, V(x, 1, 3), m, order=(0,))` | shape `(3,)` | shape `(1, 3)` |
| `message_shape_check` | three samples, `incoming_right=BoundaryMessage(np.ones((1, x.r)))` | three numbers | `ValueError`: the message has one sample |
| `rank_zero_tucker` | `z, mz = ref.random_t3(rng, tucker_ranks=(2, 0, 3))`: `ut3.apply(z, V(z, 3), mz)` | `6e5, 1e7, -2e7` | `0, 0, 0` |
| `apply_masks_stack` | `ut3.apply(s, V(s, 3), ms0)`, `ms0` the masks of element 0 without a stack axis | numbers up to `3e17` | `ValueError` |
| `probe_masks_default` | `ut3.probe(x, V(x, 3))` | numbers up to `2e20` | `TypeError`: `masks` is required |

## 2. The reading

`T_c` is the tensor of stack element `c`, its legs closed as stated. `w_i(s)` are the vectors, polynomials in `s` where there are jets.
The letters are the marks below the table; G and J are about whole files and stand at no single test.

| Test | Its claim in one line | Marks |
|---|---|---|
| **Frontend, `TestApply`** | | |
| `test_definition` | `z[W, c] = T_c(w_0, ..., w_{d-1})` | |
| `test_jets` | `z[k, W, c]` is the coefficient of `s^k` in `T_c(w_0(s), ...)`, for `k` up to `order` | A |
| `test_boundary_vectors` | the same with `T_c = sum_ab u_a T_ab v_b`, `u` and `v` one for all or one for each sample and element | |
| `test_open_legs` | `z[..., a, b]` is the value of `T_ab`, for one leg open and for both | |
| `test_messages` | `T(w) = sum_ab l(s)_a M_ab(s) r(s)_b` for a chain cut in three; and an empty message gives 0 | B, E, F, H |
| `test_without_masks_every_slot_is_real` | with `masks=None`, `z` is the value of the whole supercores | |
| `test_refuses_what_does_not_fit` | 13 misfits each raise, naming the argument | C, D |
| **Frontend, `TestProbe`** | | |
| `test_definition` | `z_i[W, c] = T_c(..., w_{i-1}, . , w_{i+1}, ...)`, with the mode sizes of `x` | |
| `test_jets` | its Taylor coefficients up to `order` | A, I |
| `test_boundary_vectors` | the same with boundary vectors | |
| `test_open_left_leg` | `z_i[..., a, :]` is the probe of `T_a` | |
| `test_refuses_an_open_right_leg` | `incoming_right='open'` raises `TypeError` (a limitation, called one) | |
| `test_messages` | the probes of the middle piece are those of the whole; and an empty message gives 0 | B, E, F, H |
| `test_without_masks_every_slot_is_real` | with `masks=None`, the probes of the whole supercores | |
| `test_refuses_what_does_not_fit` | the same 13 misfits | C, D |
| **Backend, `TestUt3Apply`** | | |
| `test_definition` | `z[W, c] = T_c(w_0, ..., w_{d-1})`, every slot real | |
| `test_jets` | its Taylor coefficients up to `order` | A |
| `test_boundary_legs` | the same with each leg closed by vectors or open, with and without jets | |
| `test_messages` | as in the frontend | B, E, F, H |
| `test_refuses_what_does_not_fit` | 13 misfits each raise, naming the argument | D |
| **Backend, `TestUt3Probe`** | | |
| `test_definition` | `z[i, W, c] = T_c(..., w_{i-1}, . , w_{i+1}, ...)` | |
| `test_jets` | its Taylor coefficients up to `order` | A |
| `test_boundary_legs` | the same with each leg closed or open, the right leg after the mode | |
| `test_messages` | as in the frontend | B, E, F, H |
| `test_refuses_what_does_not_fit` | the same 13 misfits as `TestUt3Apply` | D |

### An input that cannot show the mistake

**A. Two jet variables, vectors stored with too many slots (4 tests).** Only `order=(2, 1)` with stored sizes `(2, 3)` has a slot to drop. Mixing up the two
orders then keeps a slot too many, which a later step drops anyway. With `order=(1, 2)` and sizes `(2, 3)` the same mistake loses a coefficient
(`jets_leaf_first_order`).

**B. The top coefficient of a message at `order=(2,)` (4 tests).** Each outer piece has one mode and vectors with two slots, so what it sends has degree 1.
Its slot 2 is zero at all five seeds tried. A copy that sets the last slot of a one-variable message to zero passes both files. This copy was made after
reading and is not in the table. The case `order=(1, 1)` has numbers in all its slots, but only for two variables. Vectors with three slots would do.

**C. Masks of another stack (2 tests).** `(3,)` against `(2,)` is a clash that numpy itself would refuse. Masks with no stack broadcast,
and only the function's own check stops them (`apply_masks_stack`).

**D. Messages of a wrong shape (4 tests).** The one wrong message lacks an axis. One with the right number of axes and a size 1 broadcasts
(`message_shape_check`). The backend's "cores of another stack" uses a size 1 for this reason, and is the better model.

### Several claims

**E. `test_messages` (4 tests).** The cut and "an empty message is zero" are two claims. The second is tried on the left only.

### An identity that the test proves for itself

**F. The cut in three (4 tests).** The argument holds. The whole is the middle piece contracted with what the outer two give with the cut leg open; the three
factors are polynomials in `s`, and a coefficient up to `order` of a product needs only coefficients up to `order` of the factors. The frontend
also puts junk in the messages where a slot is not real, which is right to do.

### A helper to study

**G. `definition`.** It calls `sampling_definitions.z(kind, (B, G, G, G), ..., centers=(B, G))`. Why `G` stands three times, and what centers are, is
explained only in a module of 5,566 lines. One sentence in the helper's docstring would do. I read the path behind it: it forms the dense tensor
and multiplies polynomials with explicit loops, and shares nothing with the engine but argument checks. So the expected values are independent.

**H. `cut_in_three` (4 tests).** 18 lines in the frontend, 8 in the backend. The frontend's is the hardest thing to read in either file. I see no much
simpler way to make the messages without the engine.

### Other

**I. A comment that is not right.** `TestProbe.test_jets` gives `scale=1.0` because the result is "zero above the degree `d - 1`". The arrays compared hold all
the coefficients, the lower ones too, so the default scale works, as it does in the backend's test.

**J. The frontend file imports two things from the backend,** `sampling_definitions` and `BoundaryMessage`. The guidance asks that a frontend test not reach
there. `BoundaryMessage` has no frontend name, though the frontend's signatures take one.

### Claims not found

No claim is made twice within a file. These I expected and did not find:

| Missing | Planted fault it let through |
|---|---|
| boundary vectors with one mode | `one_mode_left`, `one_mode_right` |
| boundary vectors for a sample stack with two axes, for samples without a stack `C`, and for a stack without samples | `vector_first_of_samples` |
| a Tucker edge of rank 0, a boundary leg of rank 0 | `rank_zero_tucker` |
| `order=(0,)` keeps its jet axis | `order_zero_axis` |
| `masks` is required | `probe_masks_default` |
| the parts of a message that a function does not read do no harm | none planted before reading; a copy that refuses an unread `dot` passes both files |
| no samples, `W = (0,)` | none planted |

The library is right on all of these.

### Lines of helpers and of tests

| File | Helper functions | Tables of cases | Test methods, with `setUp` |
|---|---|---|---|
| `test_apply_probe.py` | 58 | 16 | 138 |
| `test_backend_apply_probe.py` | 41 | 15 | 93 |

## What would close the gaps

| Change | Closes |
|---|---|
| a case with one mode in the tests of boundary vectors | `one_mode_left`, `one_mode_right` |
| samples `W = (4, 2)` in one of the cases with a vector for each | `vector_first_of_samples` |
| in `JETS`, stored sizes `(2, 3)` for `order=(1, 2)` | `jets_leaf_first_order`, mark A |
| a row of `JETS` with `order=(0,)` | `order_zero_axis` |
| a row of `INPUTS` with `tucker_ranks=(2, 0, 3)` | `rank_zero_tucker` |
| in `misfits`, masks with no stack, and a message with one sample for three | `apply_masks_stack`, `message_shape_check`, marks C and D |
| one line: a call without `masks` raises `TypeError` | `probe_masks_default` |
| three jet slots for the vectors of `cut_in_three` at `order=(2,)` | mark B |

The copies and scripts are in `/media/nick/Expansion/t3toolbox_work/scratch/j37_check` (`plant.py`, `plant2.py`, `cases.py`, `shows.py`, `missing.py`, `look.py`).
