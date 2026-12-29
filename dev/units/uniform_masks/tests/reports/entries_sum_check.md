# A check of the tests of `entries` and `sum`

Of `tests/uniform/test_entries_sum.py` (frontend) and `tests/uniform/test_backend_entries_sum.py` (backend). The faults were written and planted before
the tests were read. Both files pass on the tree, also at five other seeds.

## The faults

31 faults, each checked first to change a result or a refusal on a valid input. **6 were seen by neither file**, in bold below.

FE is `uniform/tucker_tensor_train.py`; UT, SV, SS are `ut3_sampling.py`, `sampling_variables.py`, `sampling_steps.py` of `backend/sampling/`; MA is
`backend/algebra/ut3_masking.py`. A dash: the fault cannot reach the backend function, or changes nothing where every mode has size `N`. In brackets, the
number of test methods that fail.

| Fault | Where | Frontend file | Backend file |
|---|---|---|---|
| **The index** | | | |
| a negative coordinate counts from the width `N`, not from the mode size | FE `entries` | seen (4) | - |
| it counts from the size of the first mode, in every mode | SV `uniform_index` | seen (3) | - |
| a coordinate below `-N_i` is accepted | SV `uniform_index` | seen (1) | seen (1) |
| the range is checked for the first sample only | SV `uniform_index` | seen (1) | seen (1) |
| the mode sizes are laid out for one sample axis at most | SV `uniform_index` | seen (4) | seen (3) |
| two sample axes swapped in the columns read | SS `xi_gather_step` | seen (5) | seen (3) |
| **the caller's index array is overwritten with the wrapped one** | SV `uniform_index` | **no** | **no** |
| an index `(d,)` without a stack gives shape `(1,)`, not `()` | UT `ut3_entries` | seen (1) | seen (1) |
| **with no samples, `W = (0,)`, the result loses its stack and leg axes** | UT `ut3_entries` | **no** | **no** |
| **The masks** | | | |
| `entries` reads the masks as prefix masks (rank kept, gaps lost) | FE | seen (5) | - |
| `sum` does | FE | seen (1) | - |
| `entries` takes an edge of rank 0 to have its slot 0 | FE | seen (1) | - |
| `sum` does | FE | seen (1) | - |
| `entries` uses the masks of stack element 0 for all | FE | seen (5) | - |
| `sum` does | FE | seen (1) | - |
| `entries` does not mask the left leg | FE | seen (5) | - |
| `entries` does not mask the right leg | FE | seen (5) | - |
| `sum` does not mask the right leg | FE | seen (1) | - |
| `entries` does not mask the Tucker edges | FE | seen (5) | - |
| `sum` adds what is stored past the mode sizes | FE | seen (2) | - |
| `sum` does so with `masks=None` only | FE | seen (1) | - |
| **the Tucker supercore is read raw when all modes have one size, though `N` is larger** | MA `_read_through_shape` | **no** (by luck at other seeds) | - |
| **Closing vectors, messages, open legs** | | | |
| a message at the right end is read as `'ones'` | FE `entries` | seen (1) | - |
| one vector per sample: that of the first sample is used for all | SV `_boundary_vector` | seen (2) | seen (1) |
| one vector per stack element: that of the first is used for all | SV `_boundary_vector` | seen (2) | seen (1) |
| **a vector `W + C + (r,)` at one end while the other leg is open: the leg's axis is forgotten** | SV `_boundary_vector` | **no** | **no** |
| **a message at one end while the other leg is open: the leg's axis is put before `W`** | SV `_message_part` | **no** | **no** |
| both legs open: the two axes swapped | SV `_legs_out` | seen (1) | seen (1) |
| the width of a closing vector is not checked | SV `sampling_variables` | seen (1) | seen (1) |
| **with one mode, the right closing vector is read as ones** | SS `mu_close_step` | **no** | **no** |
| **The sum** | | | |
| two stack axes swapped in the result | UT `ut3_full_sum` | seen (1) | seen (1) |

That the backend file sees no fault in the masks is right: its functions take none.

### The six that no test saw

All with `rng = np.random.default_rng(0)`; `ref` is `_uniform_reference`.

**1. The index overwritten.** The values are right; the caller's array is not what it was.

```python
x, masks = ref.random_t3(rng)
index = np.array([[-1], [-2], [0]])
ut3.entries(x, index, masks)
index.ravel()                         # faulty: [3 3 0].  Right: [-1 -2 0]
```

**2. No samples.**

```python
x, masks = ref.random_t3(rng, stack=(2,))
ut3.entries(x, np.zeros((3, 0), dtype=int), masks).shape          # faulty: (0,).  Right: (0, 2)
```

**3. All modes of one size, below the width.**

```python
x, masks = ref.random_t3(rng, shape=(4, 4, 4), N=5)
ut3.sum(x, masks), ref.dense(x, masks).sum()                      # faulty: -1.4e8.  Right: 11.576
```

The input `'one mode'` is such a tensor, if its width `N` is drawn as 5 and not as 4. The file's own seed draws 4. Of six other seeds, two see the fault.

**4 and 5. A vector, or a message, for each sample while the other leg is open.**

```python
x, masks = ref.random_t3(rng)
a = rng.standard_normal((4, x.r))
ut3.entries(x, np.zeros((3, 4), dtype=int), masks, a, 'open')                    # faulty 4: ValueError.  Right: an array (4, 5)
ut3.entries(x, np.zeros((3, 4), dtype=int), masks, BoundaryMessage(a), 'open')   # faulty 5: ValueError.  Right: an array (4, 5)
```

With as many samples as the leg has slots (5 of each) neither fault raises, and the values are wrong: off by 39 where the largest is 23.

**6. One mode and a right closing vector.**

```python
x, masks = ref.random_t3(rng, shape=(4,), N=5)
b = rng.standard_normal(x.r)
ut3.entries(x, np.array([[0, 1]]), masks, 'ones', b)              # faulty: [2.007, -1.623].  Right, ref.dense(x, masks, 'ones', b)[:2]: [1.430, -0.578]
```

(The numbers in 3 and 6 depend on what was drawn before from `rng`: they are from one script, `show.py` in the scratch folder, which runs the six in the
order 1, 3, 6, 4 and 5, 2.)

## The reading

`T_ab` is the tensor at slots `a`, `b` of the two legs, and `T = sum_ab T_ab`. Letters refer to the marks below.

| Test | Its claim in one line | Marks |
|---|---|---|
| **Frontend, `TestEntries`** | | |
| `test_definition` | `entries(x, i) = T[i]` for every multi-index `i >= 0` | C |
| `test_one_multi_index` | the same for an index `(d,)`: the result has shape `C` | |
| `test_negative_coordinates_count_from_the_end_of_the_mode` | `entries(x, i - shape) = T[i]` | |
| `test_boundary_vectors` | `entries(x, i, u, v) = sum_ab u_a T_ab[i] v_b`, with `u`, `v` of shape `(r,)` or `W + C + (r,)` | E |
| `test_open_legs` | `entries(x, i, 'open', v)[.., a] = sum_b T_ab[i] v_b` at real slots `a`; likewise at the right end and at both | A, E |
| `test_boundary_message` | `entries(x, i, M(u, *), M(v, *)) = entries(x, i, u, v)` | F |
| `test_without_masks_every_slot_is_real` | with `masks=None`, `entries(x, i) = T[i]` for the `T` of the whole supercores | |
| `test_refuses_a_coordinate_out_of_range` | `i_k = N_k` and `i_k = -N_k - 1` raise, in each mode `k` | B |
| `test_refuses_what_is_not_an_index` | an index that is not one integer array of `d` rows raises | |
| `test_refuses_a_vector_of_another_shape` | `u` and `v` of a shape other than `(r,)` and `W + C + (r,)` raise | |
| **Frontend, `TestSum`** | | |
| `test_definition` | `sum(x) = sum_i T[i]` for each stack element | D |
| `test_without_masks_every_slot_is_real` | with `masks=None`, the same within the mode sizes | |
| **Backend, `TestUt3Entries`** | | |
| `test_definition` | `ut3_entries(cores, i) = T[i]`, modes of size `N` | |
| `test_one_multi_index` | the same for an index `(d,)` | |
| `test_negative_coordinates_count_from_the_width` | `ut3_entries(cores, i - N) = T[i]` | |
| `test_boundary_legs` | three: `sum_ab u_a T_ab[i] v_b`; a message counts as its plain part; an open leg is an axis | A, E |
| `test_refuses_a_coordinate_out_of_range` | `i_k = N` and `i_k = -N - 1` raise, in each mode `k` | B |
| `test_refuses_what_is_not_an_index` | an index that is not one integer array of `d` rows raises | |
| `test_refuses_a_vector_of_another_shape` | `u` and `v` of a shape other than `(r,)` and `W + C + (r,)` raise | |
| **Backend, `TestUt3FullSum`** | | |
| `test_definition` | `ut3_full_sum(cores) = sum_i T[i]` for each stack element | |

### The marks

**A. Several claims, or a claim that has to be worked out (2).**
- Backend `test_boundary_legs` makes three claims, over seven cases. The frontend file has a test for each of them.
- Frontend `test_open_legs` makes one claim, but I had to work through the body to find it. Whether a leg is open is read off
  `isinstance(left, str)`, the index of the real slots is built from lists multiplied by booleans, and the expected value is indexed in two ways
  depending on which leg is open. The backend's way, `T_ab[i]` once and an `einsum` for each case, reads as the mathematics.

**B. A correct implementation could fail it (2, both slight).** The two range tests want the words `mode 0`, `mode 1`, `mode 2` in the message. That the
error names the mode is worth asking; this asks for one spelling of it.

**C. An input that cannot show its mistake (1).** `'a mode as wide as the store'` in frontend `TestEntries.test_definition`. `entries` reads the columns
below `N_i` only, so how wide the store is cannot matter there: with the numbers past every `N_i` replaced by 7e5, the entries did not change at all. In
`TestSum`, which shares the table, the case has a purpose.

**D. An input that shows its mistake by luck (1).** `'one mode'` in `TestSum.test_definition`: fault 3 above. `N=5` in that line makes it certain.

**A bound or an identity proved in the test:** none.

**A helper that had to be studied:** none. `modes_first` is in both files, word for word.

**E. A claim made twice (3).** The tests of closing vectors and open legs draw their index with negative coordinates, which have a test of
their own. So a mistake in counting from the end also turns `test_boundary_vectors` and `test_open_legs` red (seen with the two faults of that kind),
though nothing is wrong at the legs. With `0 <= i < N_i` drawn there, a red test would point at the argument that is at fault. The backend's
`test_boundary_legs` draws its index in the same way.

**F. The expected value comes from the function under test (1).** `test_boundary_message` compares `entries` with `entries`. It holds up only because
`test_boundary_vectors` anchors the other side. The backend file compares messages with the dense tensor.

**G. Expected and not found (8).**
1. A vector or a message for each sample at one end while the other leg is open (faults 4 and 5). This is where two options meet; the tests of open legs
   close the other end with a single vector `(r,)`.
2. `sum` where all modes have one size and the store is wider (fault 3).
3. One mode with a closing vector, or an open leg (fault 6).
4. No samples, `W = (0,)`: shape `(0,) + C` (fault 2).
5. The arguments are not changed (fault 1). The value returned is right, so whether this deserves a test is a matter of judgement.
6. Closing vectors where one of the blocks is absent: `C + (r,)` for an index `(d,)`, and `W + (r,)` without a stack. Both are right today.
7. Refusals of the other arguments: masks that do not fit `x` (another width, another stack), and ragged cores at the backend. All raise today. They
   may belong in a table that many functions share.
8. A message whose plain part is `None` stands for zero, so the entries are 0. That is what happens today, and the docstring of `BoundaryMessage` says so.

**H. Imports (2, both slight).** The frontend file takes `BoundaryMessage` from the backend, since the frontend has no name for it, though its signatures use
the class. The backend file builds a `UT3Supercores` in order to use the reference module.

### Lines

| File | Helpers | Tests |
|---|---|---|
| frontend | 6 (`random_index`, `modes_first`) | 100, in 12 methods |
| backend | 10 (`random_cores`, `as_t3`, `modes_first`) | 73, in 8 methods |

The tables `INPUTS` (8 lines and 6) are counted in neither.
