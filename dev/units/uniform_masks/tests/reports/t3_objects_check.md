# Check of the tests of a uniform T3 and its masks as objects

Files checked: `tests/uniform/test_t3_objects.py` (frontend, 20 tests) and `tests/uniform/test_backend_t3_objects.py` (backend, 16 tests, one of them an
expected failure). Both are green on the library as it is, at their own seeds and at 8 others, in about 1.5 s each.

69 faults were planted. **5 were seen by no test, and a sixth (d07) only by accident.** All six come from an input that hides the mistake, and each is caught by one more case,
given below and run.

## The faults

The faults were written down before the test files were opened, and each was seen to change a result or a refusal on a valid input. "Where" is the file that was edited. The
last two columns name the tests that turned red, without their `test_`.

| | Fault | Where | Frontend file | Backend file |
|---|---|---|---|---|
| a01 | `apply_masks(x, None)` returns `x`: the slots past the mode sizes stay | `tucker_tensor_train.py` | yes: `every_slot_real` | no |
| a02 | `apply_masks` zeroes the rank slots only, not past the mode sizes | `tucker_tensor_train.py` | yes: `definition`, `every_slot_real` | no |
| a03 | The TT supercore is not masked on its right bond | `ut3_masking.py` | yes: `definition` | yes: `a_stack_of_directions_at_each_point`, `definition` |
| a04 | The right boundary leg alone is not masked | `ut3_masking.py` | yes: `definition` | yes: `a_stack_of_directions_at_each_point`, `definition` |
| a05 | The TT supercore is not masked on its Tucker edge | `ut3_masking.py` | yes: `definition` | yes: `a_stack_of_directions_at_each_point`, `definition` |
| a06 | The mode sizes are read only where every one of them is less than `N` | `ut3_masking.py` | no | no |
| a07 | Every stack element is masked with the union of the masks over the stack | `ut3_masking.py` | yes: `definition` | yes: `a_stack_of_directions_at_each_point`, `definition` |
| a08 | Cores with a stack `K` in front of `C`: where `K = C` as sizes, the masks are laid along `K` | `ut3_masking.py` | no | no |
| a09 | Cores with a stack `K`: the TT supercore is masked at the first element of `K` only | `ut3_masking.py` | no | yes: `a_stack_of_directions_at_each_point` |
| a10 | The first `rank` slots are taken as real, whatever the masks say | `ut3_masking.py` | yes: `definition` | yes: `a_stack_of_directions_at_each_point`, `definition` |
| a11 | A Tucker edge without a real slot is read as one with every slot real | `ut3_masking.py` | yes: `definition` | yes: `definition` |
| a12 | The caller's TT supercore is overwritten with the masked one | `ut3_masking.py` | yes: `definition` | yes: `definition` |
| a13 | With one mode the mode size is not read | `ut3_masking.py` | yes: `definition` | yes: `definition` |
| a14 | Masks that do not fit the cores are not refused (they broadcast) | `ut3_masking.py` | no | yes: `refuses_what_does_not_fit` |
| b01 | A TT width below the largest TT rank is accepted, and the rank cut | `ut3_masking.py` | no | yes: `refuses_a_width_below_a_rank` |
| b02 | The widths are compared with the ranks of the first stack element only | `ut3_masking.py` | no | yes: `refuses_a_width_below_a_rank` |
| b03 | A Tucker rank zero gives one real slot | `ut3_masking.py` | no | yes: `from_sequences`, `ranks_that_vary_over_a_stack` |
| b04 | TT ranks that are not one more than the Tucker ranks are accepted | `ut3_masking.py` | no | yes: `refuses_ranks_that_do_not_fit` |
| b05 | The right boundary leg gets one real slot whatever its rank | `ut3_masking.py` | no | yes: `ranks_that_vary_over_a_stack` |
| c01 | A boundary vector is returned as given, not zero off the real slots | `ut3_masking.py` | no | yes: `definition` |
| c02 | One vector for a whole stack is masked with the mask of the first element, and has no stack | `ut3_masking.py` | no | yes: `definition` |
| c03 | A vector of width 1 on a wider leg is not refused but spread over the leg | `ut3_masking.py` | no | yes: `refuses_a_vector_that_does_not_fit` |
| c04 | A boundary vector is masked at the first `rank` slots, not at the real ones ('ones' is right) | `ut3_masking.py` | no | yes: `definition` |
| c05 | `'ones'` gives a one at every slot, real or not | `ut3_masking.py` | no | yes: `definition` |
| d01 | Only the numbers of real slots are compared | `ut3_masking.py` | no | yes: `refuses_other_slots` |
| d02 | A real slot past the other leg's width is not noticed | `ut3_masking.py` | no | yes: `refuses_other_slots` |
| d03 | Refused only where a slot differs in every stack element | `ut3_masking.py` | no | yes: `one_slot_of_one_element`, `stacks_of_two_shapes` |
| d04 | `mask_x` with a stack `K` in front: only its first element is compared | `ut3_masking.py` | no | yes: `stacks_of_two_shapes` |
| d05 | A slot real in `mask_y` and not in `mask_x` is not noticed | `ut3_masking.py` | no | yes: `one_slot_of_one_element`, `refuses_other_slots` |
| d06 | Legs of two widths with the same real slots are refused | `ut3_masking.py` | no | yes: `accepts_the_same_slots`, `refuses_other_slots` |
| d07 | A leg without a real slot fits every leg | `ut3_masking.py` | no | yes: only as an unexpected success of `legs_that_store_no_slot`, see below |
| e01 | The Tucker widths of the two supercores may differ | `tucker_tensor_train.py` | yes: `refuses_parts_that_do_not_fit` | no |
| e02 | The left and right widths of the TT supercore may differ | `tucker_tensor_train.py` | yes: `refuses_parts_that_do_not_fit` | no |
| e03 | The stacks of the two supercores may differ | `tucker_tensor_train.py` | yes: `refuses_parts_that_do_not_fit` | no |
| e04 | The numbers of cores in the two supercores may differ | `tucker_tensor_train.py` | yes: `refuses_masks_that_do_not_fit`, `refuses_parts_that_do_not_fit` | no |
| e05 | A mode size above the padded `N` is accepted | `tucker_tensor_train.py` | yes: `refuses_parts_that_do_not_fit` | no |
| e06 | A `shape` of another length than `d` is accepted | `tucker_tensor_train.py` | yes: `refuses_parts_that_do_not_fit` | no |
| e07 | `shape` keeps the numpy integers it was given | `tucker_tensor_train.py` | yes: `shape_becomes_python_integers` | no |
| e08 | `size` overflows int64 for many modes | `tucker_tensor_train.py` | yes: `size_of_a_huge_tensor` | no |
| e09 | `size` counts the whole stack | `tucker_tensor_train.py` | yes: `sizes` | no |
| e10 | `stack_shape` of a stack with two axes has one | `tucker_tensor_train.py` | yes: `definition`, `sizes` | no |
| e11 | `uniform_structure` gives `n` and `r` in the wrong order | `tucker_tensor_train.py` | yes: `sizes` | no |
| e12 | `contains_jax` looks at the Tucker supercore only | `tucker_tensor_train.py` | yes: `to_jax_and_to_numpy` | no |
| e13 | `copy` shares the TT supercore | `tucker_tensor_train.py` | yes: `copy` | no |
| e14 | The `==` that `dataclass` generates replaces the refusal: ValueError from numpy, or True where the arrays are the same | `tucker_tensor_train.py` | yes: `equality_is_refused` | no |
| e15 | `x - y` returns the difference of the arrays | `tucker_tensor_train.py` | yes: `sums_are_refused` | no |
| e16 | `0 + x` returns `x`, so `sum([x])` does (`sum([x, y])` still raises) | `tucker_tensor_train.py` | no | no |
| e17 | `to_numpy` leaves the TT supercore on jax | `tucker_tensor_train.py` | yes: `to_jax_and_to_numpy` | no |
| e18 | A `UT3Supercores` can be hashed (by identity) | `tucker_tensor_train.py` | yes: `equality_is_refused` | no |
| g01 | `data_size` counts Tucker cores at the padded `N` | `tucker_tensor_train.py` | yes: `definition` | no |
| g02 | `data_size` of a stack: the first element times the number of elements | `tucker_tensor_train.py` | yes: `definition` | no |
| g03 | `data_size` counts boundary legs as of rank 1 | `tucker_tensor_train.py` | yes: `definition` | no |
| g04 | `data_size(x, None)` counts the slots past the mode sizes | `tucker_tensor_train.py` | yes: `definition` | no |
| g05 | `data_size` with masks of another stack is not refused | `tucker_tensor_train.py` | yes: `refuses_masks_that_do_not_fit` | no |
| h01 | TT masks for `d` bonds instead of `d + 1` are accepted | `masks.py` | yes: `refuses_parts_that_do_not_fit` | no |
| h02 | The stacks of the two masks may differ | `masks.py` | yes: `refuses_parts_that_do_not_fit` | no |
| h03 | A TT mask of integers or numbers is accepted | `masks.py` | yes: `refuses_parts_that_do_not_fit` | no |
| h04 | The masks are views of the caller's arrays, and change when those do | `masks.py` | yes: `never_changes` | no |
| h05 | The arrays held can be written to | `masks.py` | yes: `never_changes` | no |
| h06 | Masks of two shapes with the same bytes are equal | `common.py` | yes: `unequal_masks` | no |
| h07 | Masks with the same widths and ranks are equal, whatever slots are real | `common.py` | no | no |
| h08 | Masks that differ on the bonds alone are equal | `common.py` | yes: `unequal_masks` | no |
| h09 | Equal masks hash by identity | `common.py` | yes: `equal_masks` | no |
| h10 | `tt_ranks` counts up to the last real slot, gaps included | `masks.py` | yes: `definition`, `sizes_and_ranks` | no |
| h11 | `stack_shape` of masks with two stack axes has one | `masks.py` | yes: `sizes_and_ranks` | no |
| h12 | `masks.r` is the largest rank, not the width | `masks.py` | no | no |
| h13 | `to_jax` moves the Tucker mask only | `masks.py` | yes: `to_jax_and_to_numpy` | no |
| h14 | Masks with an edge of rank zero are refused | `masks.py` | yes: `definition`, `refuses_masks_that_do_not_fit`, `sizes_and_ranks` | yes: `definition` |
| h15 | The fields can be assigned, and the cached hash and ranks are then stale | `masks.py` | yes: `never_changes` | no |

Many rows are "no" in one column because the function is tested in the other file only. For the faults in `ut3_apply_masks`, which `apply_masks` calls, both columns count. Eight faults that random
inputs might hide (a04, a07, b05, c02, c04, d03, g02, h10) were run at three other seeds, and were seen at each.

### What no test saw

In each: the input, what the faulty function returns, what is right.

**a06. The mode sizes are read only where all of them are below `N`.** The most important of the six, because `N = max(shape)` with modes that differ is what `from_t3` makes by default.

    x = ut3.UT3Supercores(np.ones((2, 1, 5)), np.ones((2, 1, 1, 1)), (3, 5))
    masks = ut3.UT3Masks(np.ones((2, 1), bool), np.ones((3, 1), bool))
    ut3.apply_masks(x, masks).tucker_supercore[0, 0]      # faulty [1, 1, 1, 1, 1], right [1, 1, 1, 0, 0]

With 100 at the two padded slots, the faulty library gives `ut3.norm(x, masks) = 316.25`, and the right value is 3.873. The inputs of both `test_definition` are `N = max(shape) + 1` (the default of `random_t3`),
`shape=(5, 5), N=5`, where no slot is padding, and `N = 10`. Missing: `shape=(4, 5, 6), N=6`.

**h12. `masks.r` is the largest rank and not the width.**

    masks = ut3.UT3Masks(np.ones((1, 3), bool), np.array([[1, 0, 1, 0], [0, 1, 0, 0]], bool))
    masks.r                                               # faulty 2, right 4

`test_sizes_and_ranks` sets one edge of each mask to full rank, so there the largest rank is the width, at every seed. The same holds of `masks.n`.

**h07. Masks with the same widths and ranks are equal, and hash alike, whatever slots are real.**

    mr = np.ones((2, 1), bool)
    ut3.UT3Masks(np.array([[True, False]]), mr) == ut3.UT3Masks(np.array([[False, True]]), mr)     # faulty True, right False

`test_unequal_masks` flips one entry, which changes a rank. As a static argument under `jit`, two such masks would share one compiled program, with the wrong slots in it. Missing: one real slot moved.

**d07. A leg without a real slot fits every leg.**

    ut3_require_same_slots(np.array([False, False]), np.array([True, False]), 'x', 'y', 'f')       # faulty: accepted, right: ValueError

The backend file does turn red, but only because the expected failure `test_legs_that_store_no_slot` then passes. Once that bug is repaired and the mark is removed, nothing sees this fault.
Missing: `[0, 0]` against `[1, 0]`, in both orders.

**e16. `0 + x` returns `x`.** Python's `sum` starts from 0, so `sum([x])` then works.

    x, _ = ut3.zeros((4, 5), 1, 1)
    sum([x])                                              # faulty: x, right: TypeError

`test_sums_are_refused` calls `sum([x, y])`, which still raises at the second step. Minor. Missing: `sum([x])`.

**a08. Supercores with a stack `K` in front of `C`: where `K` and `C` have the same sizes, the masks are laid along `K`.**

    K = C = (2,)
    cores = np.ones((1,) + K + C + (2, 1)), np.ones((1,) + K + C + (1, 2, 1))
    masks = np.array([[[True, False], [False, True]]]), np.ones((2, 2, 1), bool)
    ut3_apply_masks(cores, (1,), masks)[0][0, 0, 1, :, 0]    # k = 0, c = 1: faulty [1, 0], right [0, 1]

`test_a_stack_of_directions_at_each_point` has `K` and `C` of different sizes, as the guidance page advises, and so sees the plainer form of this mistake. The planted form is wrong only
at equal sizes, which is contrived. Worth a line only if one is wanted for `K = C`.

The six missing cases were written as six small tests in the scratch folder: green on the library, and each red on its own fault only.

## The reading

Marks: **several** = several claims; **input** = an input that cannot show the mistake; **free** = a correct implementation could fail it; **twice** = a claim made twice; **missing** = an expected claim not found.

### Frontend, `test_t3_objects.py`

| Test | Its claim in one line | Marks |
|---|---|---|
| **UT3Supercores** | | |
| `sizes` | for `B: (d,)+C+(n,N)`, `G: (d,)+C+(r,n,r)`: `x` holds `B`, `G`, reads off `d, N, n, r, C`, and `size = prod N_i` | |
| `size_of_a_huge_tensor` | `size = 10^30` exactly, for 30 modes of size 10 | |
| `shape_becomes_python_integers` | every `N_i` is an `int`, also when given as `np.int64` | free |
| `refuses_parts_that_do_not_fit` | an error unless `d, C, n, r = r', len(shape)` agree and `0 <= N_i <= N`, in safe and unsafe mode | |
| `parts_are_not_replaced` | no field can be assigned | |
| `copy` | `y = x.copy()` keeps its numbers when those of `x` are overwritten | |
| `to_jax_and_to_numpy` | both keep the numbers and `shape`; `contains_jax` is true iff at least one array is on jax | several |
| `equality_is_refused` | `x == y` and `x != y` raise unless `y` is `x`; `x` has no hash | several, free |
| `sums_are_refused` | `x ± y`, `sum([x, y])`, and `±` with a number or an array on the left raise, naming `direct_sum` | input, free |
| **UT3Masks** | | |
| `sizes_and_ranks` | `rank(e, c)` is the number of real slots of edge `e` of element `c`; `n, r, C` are read off the shapes | input |
| `refuses_parts_that_do_not_fit` | an error unless the masks are boolean, over `d` and `d + 1` edges, with one `C`, in safe and unsafe mode | |
| `never_changes` | the masks held are copies, read-only, and the fields cannot be assigned | |
| `equal_masks` | same entries: equal, with one hash, whatever the memory order | |
| `unequal_masks` | one entry flipped, another width, another stack, or no `UT3Masks`: not equal | input |
| `to_jax_and_to_numpy` | both keep the entries and change the kind of array | |
| **apply_masks** | | |
| `definition` | `(P B, P G)`, with `P` the projection on the real entries; `x` is not changed | input, several, twice |
| `every_slot_real` | with `None`, `B_i[..., N_i:] = 0` and the rest is as it was | |
| `refuses_masks_that_do_not_fit` | an error unless the masks have the sizes of `x`; both must be the objects, and the masks are required | twice |
| **data_size** | | |
| `definition` | the sum over `c, i` of `n_i N_i + r_i n_i r_(i+1)`, with masks and with `None` | |
| `refuses_masks_that_do_not_fit` | as for `apply_masks` | twice |

### Backend, `test_backend_t3_objects.py`

| Test | Its claim in one line | Marks |
|---|---|---|
| **ut3_make_masks** | | |
| `from_sequences` | `mask[e, j] = (j < rank_e)`, boolean, for ranks from 0 to the width | |
| `ranks_that_vary_over_a_stack` | the same for `mask[e, c, j]`, at widths above every rank | |
| `refuses_a_width_below_a_rank` | an error if `n` or `r` is below the rank of any edge of any element | |
| `refuses_ranks_that_do_not_fit` | an error unless the ranks are integers for `d` and `d + 1` edges with one `C` | |
| **ut3_apply_masks** | | |
| `definition` | `(P B, P G)`, and the input is not changed | input, several, twice |
| `a_stack_of_directions_at_each_point` | `(P_c B_(k,c), P_c G_(k,c))` for every `k` | |
| `refuses_what_does_not_fit` | an error unless `d, C, n, r` of masks and cores agree and `N_i <= N` | |
| **ut3_boundary_vector** | | |
| `definition` | `a_k` where slot `k` is real, else 0, per element: ones, one `a` for all, one for each | |
| `an_open_leg_stays_open` | `'open'` gives `'open'` | |
| `refuses_a_vector_that_does_not_fit` | an error unless the vector is `(r,)` or `C + (r,)`, or one of the two words | |
| **ut3_require_same_slots** | | |
| `accepts_the_same_slots` | accepted when the sets of real slots are equal, at one width or two | |
| `refuses_other_slots` | refused when the sets differ: as many, more, fewer, past the other's width | several, free |
| `one_slot_of_one_element` | refused when one slot of one element differs, for each element | |
| `stacks_of_two_shapes` | `mask_x` of stack `K + C`, with size one allowed in `C`, is compared element by element with `mask_y` | |
| `refuses_what_is_not_two_masks` | an error unless the stacks are `K + ~C` and `C` and both are boolean | |
| `legs_that_store_no_slot` (expected failure) | two empty sets of slots are equal | see below |

### The marks

**An input that cannot show the mistake (5).**

- `definition` of `apply_masks` and of `ut3_apply_masks`: no input has modes of different sizes with the largest as wide as the axis (fault a06). This does not depend on the seed. "modes as wide as the axis" has all of them equal.
- `sizes_and_ranks` of the masks: `n` and `r` always equal the largest rank (h12).
- `unequal_masks`: every changed entry changes a rank (h07).
- `sums_are_refused`: `sum([x, y])` does not show that `0 + x` is refused (e16).

**Several claims (5).** None is hard to follow, and splitting is a matter of taste.

- `UT3Supercores`' `to_jax_and_to_numpy`: the numbers are kept, and when `contains_jax` is true. The second is a claim of its own, and is easy to miss under this name.
- `equality_is_refused`: the refusal, `x == x`, and no hash.
- `refuses_other_slots`: the refusal, and what the message says (`hint` is tested nowhere else).
- Both `definition`s of the masking: the result, and that the input is left alone.

**A correct implementation could fail it (4), all minor.**

- `equality_is_refused` wants `ut3.allclose` before `ut3.corewise_equal` in the message; the order is wording.
- `refuses_other_slots` wants the caller, x, y in that order, and the hint as the last words.
- `sums_are_refused` wants `direct_sum` named also for `x + 1.0` and `np.ones(3) - x`. There is no direct sum with a number, so a better message there might not name it.
- `shape_becomes_python_integers`: the reason given, that `shape` is a static key, does not need it: `(np.int64(4),)` and `(4,)` are equal with one hash. The claim is what the code does and says in a comment; the signature allows it.

**A claim made twice (2).**

- The definition of the masking, in both files, on almost the same seven inputs. The page asks for a test in each layer, so this is by design, but the frontend's could be shorter: with a06 repaired in one
  file only, the other still misses it.
- `refuses_masks_that_do_not_fit`, the same body for `apply_masks` and `data_size`. The guidance page would have a table, one row for each function.

**Expected and not found (2).**

- A leg with no real slot against one that has some (d07).
- `K` and `C` of equal sizes (a08), of little weight.

**A bound or an identity that a test proves for itself: none. A helper that had to be studied: none.** `misfits`, `INPUTS` and `compare` read at sight. The expected values come from
`ref.real_slots` and `ref.real_blocks`, a few lines of numpy each that share nothing with the library.

**The expected failure is right.** `ut3_require_same_slots` reshapes to `(-1, 0)` on two legs of width 0, and numpy raises. A user can reach it, with objects made by hand: both
classes accept width 0, `ut3.to_dense` of such a T3 works, and `ut3.inner(x, x, m, m, left_boundary='open')` raises the same numpy error. Width 0 against width 2 with nothing real is accepted.

**Two small things.** `('no TT mask', (mn, None), (TypeError, ValueError))` leaves open which error it is; today it is a `ValueError`, "must have a bool dtype; got object". The frontend file imports
`jax_available` from the backend, for a skip.

### Noticed in the library, not a fault of the tests

`ut3_boundary_vector('ones', end_mask, 'left', like)` with `like` on jax returns a numpy array, and with an array as the boundary a jax one. Its docstring says that numpy or jax is
inferred from `like` and the array. No test covers this, which is reasonable for this family.

### Lines

| File | All | Test methods | Helpers | `setUp` |
|---|---|---|---|---|
| `test_t3_objects.py` | 301 | 216 | 19 (`INPUTS` 9, `misfits` 10) | 8 |
| `test_backend_t3_objects.py` | 210 | 148 | 3 (`compare`) | 9 |
