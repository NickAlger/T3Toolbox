# Check of the tests of the conversions between uniform and ragged

Checked: `tests/uniform/test_ragged_conversions.py` (frontend, 16 test methods, 25 when run since the vector and covector functions share theirs) and
`tests/uniform/test_backend_ragged_conversions.py` (backend, 9). Both pass on the library, at their own seeds and at 12 other sets of seeds.

29 faults were chosen before the test files were opened. One was not seen (`c02`). Three more were planted after the reading, each to try a gap the reading suggested, and none of
the three was seen (`e01`, `e02`, `e03`). The four unseen are gaps in the inputs. No library function was found to give a wrong result.

## 1. The faults

Each was first shown to change a result or a refusal on a valid input. "n/a" is a fault in a frontend function, which the backend file cannot reach. Every "yes" also held at three
other sets of seeds, and `c02` stayed unseen there.

| Name | What | Where | Frontend file | Backend file |
|---|---|---|---|---|
| a01 | the default `r` is the largest interior bond, the legs left out | `t3_to_ut3` | yes | yes |
| a02 | the left leg's mask has at most one real slot | `t3_to_ut3` | yes | yes |
| a03 | default widths of 0 where every rank is 0 | `t3_to_ut3` | yes | yes |
| a04 | an `N` below the largest mode size is not refused | `t3_to_ut3` | yes | yes |
| a05 | the check of `r` skips the legs | `t3_to_ut3`, `ut3_make_masks` | yes | yes |
| a06 | the check of `n` reads the first mode only | `t3_to_ut3`, `ut3_make_masks` | yes | yes |
| a07 | a stack with two axes: TT cores laid down in the other order of the axes | `t3_to_ut3` | yes | yes |
| a08 | one mode: the right leg gets the mask of the left | `t3_to_ut3` | yes | yes |
| b01 | the right leg is read as a prefix, not through its mask | `ut3_to_t3` | yes | yes |
| b02 | the Tucker edge of the TT cores is read as a prefix | `ut3_to_t3` | yes | yes |
| b03 | every stack element is read through the TT masks of element 0 | `ut3_to_t3` | yes | yes |
| b04 | with a stack, the modes are not cut to `shape` | `ut3_to_t3` | yes | yes |
| b05 | two stack axes come back exchanged in the nested tuple | `ut3_to_t3` | yes | yes |
| b06 | one mode: the right leg is read through the mask of the left | `ut3_to_t3` | yes | yes |
| b07 | a Tucker edge of rank 0 comes back with rank 1 | `ut3_to_t3` | yes | yes |
| c01 | the ranks are compared at stack element 0 only | `ut3_corewise_from_t3` | yes, by the Tucker case only | yes, by the Tucker case only |
| **c02** | **the ranks of the two boundary legs are not compared** | `ut3_corewise_from_t3` | **no** | **no** |
| c03 | the Tucker ranks are not compared | `ut3_corewise_from_t3` | yes | yes |
| c04 | the Tucker slots of stack element 0 are used for every element | `ut3_corewise_from_t3` | yes | yes |
| c05 | the result is `max(shape)` wide, not as wide as the point | `ut3_corewise_from_t3` | yes | yes |
| c06 | a stack `K` with two axes is counted as one axis, and raises | `ut3_corewise_from_t3` | yes | yes |
| c07 | a Tucker edge of rank 0 is refused | `ut3_corewise_from_t3` | yes | yes |
| c08 | gaps are not respected at the right edge of a TT core | `ut3_corewise_from_t3` | yes | yes |
| d01 | `masks=None` takes the right leg to have one real slot | `to_t3` | yes | n/a |
| d02 | the widths `n` and `r` are exchanged | `from_t3` | yes | n/a |
| d03 | the result's `shape` is the padded `N` in every mode | `from_t3corewisecotangent` | yes | n/a |
| d04 | the trailing axes of the stack are taken for `K` | `_to_ragged` | yes | n/a |
| d05 | with a stack, covectors come back as vectors | `to_t3corewisecotangent` | yes | n/a |
| d06 | `masks=None` makes masks without the stack of `x` | `from_t3corewisetangent` | yes | n/a |
| *after the reading* | | | | |
| **e01** | **the TT ranks are not compared at all** | `ut3_corewise_from_t3` | **no** | **no** |
| **e02** | **one mode: the right leg takes the slots of the left** | `ut3_corewise_from_t3` | **no** | **no** |
| **e03** | **with a stack, an `N` given alone is ignored** | `t3_to_ut3` | **no** | **no** |

Three changes that a correct function may make were tried as well, and all tests stayed green, as they should: junk in the padding `t3_to_ut3` returns, junk in the padding
`ut3_corewise_from_t3` returns, a nudge of relative size 1e-14 in `ut3_to_t3`.

### The four that were not seen

The first two lose a refusal: a direction is accepted at a point it does not fit, and part of it is silently dropped.

```python
import numpy as np
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_corewise_from_t3, ut3_to_t3
R, shape, n, r = np.random.default_rng(0).normal, (4, 5, 6), (2, 3, 2), (4, 2, 3, 2)
v = (tuple(R(size=(2, a, N)) for a, N in zip(n, shape)), tuple(R(size=(2, r[i], n[i], r[i+1])) for i in range(3)))      # C = (2,)
mn = np.arange(4) < np.array(n)[:, None, None] * np.ones((1, 2, 1))
mr = np.arange(5) < np.array(r)[:, None, None] * np.ones((1, 2, 1))
mr[k, 1] = np.arange(5) < r[k] - 1                                  # edge k of the second point has one real slot fewer than v
dB, dG = ut3_corewise_from_t3((R(size=(3, 2, 4, 6)), R(size=(3, 2, 5, 4, 5))), v, shape, (mn, mr))
[G.shape for G in ut3_to_t3((dB, dG), shape, (mn, mr))[1][1]]       # what was stored of the second element of v
```

| Fault | Input | Returned | Right |
|---|---|---|---|
| c02 | `k = 0`, the left leg | TT cores `(3,2,2), (2,3,3), (3,2,2)`; those of `v` are `(4,2,2), (2,3,3), (3,2,2)` | `ValueError` |
| c02 | `k = 3`, the right leg | `(4,2,2), (2,3,3), (3,2,1)` | `ValueError` |
| e01 | `k = 1`, a bond | `(4,2,1), (1,3,3), (3,2,2)` | `ValueError` |

```python
v = ((R(size=(3, 5)),), (R(size=(2, 3, 2)),))                                       # e02: one mode, legs of two real slots each
mn, mr = np.ones((1, 3), bool), np.array([[1, 1, 0, 0], [0, 1, 0, 1]], bool)        # at different slots
dB, dG = ut3_corewise_from_t3((np.zeros((1, 3, 5)), np.zeros((1, 4, 3, 4))), v, (5,), (mn, mr))
np.allclose(dG[0][:2][:, :, [1, 3]], v[1][0])                                       # returned: False.   right: True

x = (tuple(R(size=(2, 2, N)) for N in (4, 5)), tuple(R(size=(2, 1, 2, 1)) for _ in range(2)))        # e03: C = (2,)
t3_to_ut3(x, N=8)[0][0].shape                                                       # returned: (2, 2, 2, 5).   right: (2, 2, 2, 8)
```

## 2. The reading

`blocks(u)` are the entries of a uniform object at its real slots, in order; `a` is the ragged object, `c` an element of `C`, `s = (k, c)` one of `K + C`.

### Frontend

| Test | Claim | Marks |
|---|---|---|
| `TestFromT3.test_definition` | `blocks(from_t3(a))[c] = cores(a)[c]`; masks `mn[i] = {j < n_i}`, `mr[i] = {j < r_i}`; widths `(max N_i, max(1, n_i), max(1, r_i))` | S |
| `.test_widths` | the widths given are the widths, and the blocks do not change | M3 |
| `.test_refuses_a_width_that_would_truncate` | `N < max N_i`, `n < max n_i` or `r < max r_i` raises | W |
| `.test_refuses_what_is_not_a_ragged_t3` | a uniform T3 raises `TypeError` | |
| `TestToT3.test_definition` | `cores(to_t3(x))[c] = blocks(x)[c]`, in a tree of shape `C` | |
| `.test_without_masks_every_slot_is_real` | `None` is the masks that are all true | |
| `.test_refuses_masks_of_another_layout` | masks of another `C`, `n` or `r` raise | |
| `_FromRagged.test_definition` (two functions) | `blocks(u)[k, c] = v[k, c]` at the masks of point `c`; `u` has the widths and `shape` of `x`, and the class of its kind | S, M2 |
| `.test_without_masks_every_slot_is_real` | the same with all slots real | |
| `.test_refuses_a_vector_that_does_not_fit_the_point` | another `N_i`, `n_i`, `r_i` or `C` raises | |
| `.test_refuses_points_of_different_ranks` | `rank(x[c]) != rank(v)` at one `c` raises | I, M1 |
| `.test_refuses_the_dual` | a covector for a vector, or the reverse, raises `TypeError` | |
| `_ToRagged.test_definition` (two functions) | `v[k, c] = blocks(u)[k, c]` at the masks of point `c`, in a tree of shape `K + C` | M2 |
| `.test_without_masks_every_slot_is_real` | the same with all slots real | |
| `.test_refuses_masks_of_another_layout` | masks whose `C` does not end the stack, or of another `n` or `r`, raise | |
| `.test_refuses_the_dual` | as above | |

### Backend

| Test | Claim | Marks |
|---|---|---|
| `TestT3ToUt3.test_definition` | as `TestFromT3.test_definition` | S |
| `.test_widths` | as in the frontend | M3 |
| `.test_refuses_a_width_that_would_truncate` | as in the frontend | W |
| `TestUt3ToT3.test_definition` | the cores are the real blocks, in a tree of shape `C` | |
| `.test_refuses_masks_of_another_layout` | masks of another `C`, `n` or `r` raise | |
| `.test_refuses_a_mode_wider_than_the_arrays` | `N_i > N` raises | |
| `TestUt3CorewiseFromT3.test_definition` | `blocks((dB, dG))[k, c] = v[k, c]`, in the widths of the point | S, M2 |
| `.test_refuses_directions_that_do_not_fit_the_point` | another `N_i`, `n_i`, `r_i` or `C` raises | |
| `.test_refuses_points_of_different_ranks` | `rank(x[c]) != rank(v)` at one `c` raises | I, M1 |

### The marks

**I. An input that cannot show the mistake it is there for (2 tests).** The `bond` case of `test_refuses_points_of_different_ranks` gives the second point *more* real slots than the
vector (4 against 3). `match_types` refuses that by itself, before the function's own comparison runs. With *fewer*, `match_types` lets it pass, and only the function's comparison
refuses. So the case passes with that comparison removed (`e01`), at any seed, since the ranks are fixed. The `Tucker edge` case has fewer (2 against 3) and works. Changing the bond's
ranks from `[3, 4]` to `[3, 2]` repairs it.

**M. A claim I expected and did not find (3).**

- M1. A boundary leg whose rank differs at one point of the stack. The test tries a Tucker edge and a bond (`c02`). A case for each leg, with fewer slots at the second point, closes it.
- M2. One mode, for the vectors and covectors. `from_t3` and `to_t3` have the case, `ut3_corewise_from_t3` and the four functions of vectors do not. In the one core both edges are
  legs, which nothing else tries (`e02`).
- M3. A width given together with a stack. `test_widths` has no stack, and the stacks of `test_definition` have default widths (`e03`). A stack in the `T3` of `test_widths` closes it.

**S. Several claims in one test (4).** The two definitions of `from_t3` and `t3_to_ut3` claim the blocks, the prefix masks and the default widths. The two of the vectors claim the blocks and
the widths of the result (the frontend's also its class and shape), and their docstrings do not mention the widths. All are part of what the function returns, and a failure says which, so
this is a remark and not a request.

**W. A claim that a correct implementation could fail (2).** `test_refuses_a_width_that_would_truncate` looks for `'N=5'` in the message: the spelling of the sentence, beside the name of the
argument. "N is 5" would fail it. The name alone would do.

**H. A helper I had to study (2, frontend).**

- `vector_blocks`: which part of `s` is `c`, and two generators unpacked in one line. It is `real_blocks` for an object with a stack `K`.
- `_FromRagged` and `_ToRagged`: to know what a test converts, one goes to the bottom of the class and reads four attributes. It saves writing about sixty lines twice, and seems worth it.

**None** of these: a bound or identity that a test proves for itself; a claim made twice in one file. The frontend and backend files repeat each other's claims for `from_t3`, `to_t3` and the
vectors, as the guidance page intends. No test reads padding, compares bits, or takes the ragged layer's computation as the expected value.

**Smaller things**

- `assert_same_cores` pairs the two families with `zip`, so a result with the Tucker cores alone passes: `assert_same_cores(([A],), ([A], [A]))` raises nothing. In the frontend the class would
  refuse such a result. In the backend nothing does.
- `random_cores`, `assert_same_cores` and `elements` stand in both files, word for word (16 lines).
- In the definitions the function is called outside `subTest`, so an exception in one case hides the cases after it.
- The gaps in the point's slots are asserted for the masks as a whole, not for each edge. At 12 other sets of seeds the assertion held.

**A remark on the library.** When a point has too few real slots at an element other than the first, the message of `ut3_corewise_from_t3` shows the ranks of element 0, which agree with the
directions: "the directions have core shapes [(4, 2, 2), (2, 3, 3), (3, 1, 1)]; the point has real ranks [2, 3, 1], [4, 2, 3, 1] ... on every stack element". The refusal is right, and what it
shows is not the misfit.

### Lines

| File | Tests | Helpers | Of these |
|---|---|---|---|
| frontend, 256 lines | 135 | 36 | four functions, 21; `setUp` and the makers of inputs, 15 |
| backend, 170 lines | 92 | 28 | four functions, 18; `setUp` and the makers of inputs, 10 |
