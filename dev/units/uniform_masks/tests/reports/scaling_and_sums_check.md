# Check of the tests of scaling and sums

`tests/uniform/test_scaling_and_sums.py` (frontend, 22 tests) and `tests/uniform/test_backend_scaling_and_sums.py` (backend, 18 tests), on numpy 2.4.6.
Both pass on the library as it is, also at 30 other seeds.

31 faults were chosen before the test files were opened. 28 are seen by at least one file, and **3 by neither**:

- `-x` computed with a sign in every TT core, wrong for an even number of modes;
- `x / 2.0` turning single precision into double;
- `unscale_modes` turning single precision into double when the scales are in double.

Two more faults in backend functions are seen by the frontend file only: `ut3_scale` by zero, and `ut3_direct_sum_masks` at an edge of rank zero.

## 1. The faults

"-" means the file cannot reach the fault: it is in a frontend method, or in a check that a frontend caller never gets to.
"both" in the second column means that the edit was made to the supercores and to the masks.

| Fault | Where | Frontend file | Backend file |
|---|---|---|---|
| `s_first_core`: `s` goes on the first TT core | `ut3_scale` | seen | seen |
| `s_tucker`: `s` goes on the last Tucker core | `ut3_scale` | seen | seen |
| `s_two_axes`: numbers for a stack of two axes are read in the wrong order | `ut3_scale` | seen | seen |
| `s_zero`: `s = 0` is read as "no scale" | `ut3_scale` | seen | **not seen** |
| `s_float32`: `s` is made double | `ut3_scale` | seen | seen |
| `s_one_mode`: nothing is scaled when `d = 1` | `ut3_scale` | seen | seen |
| `s_in_place`: the caller's TT supercore is overwritten | `ut3_scale` | seen | seen |
| `s_broadcast`: `s` of shape `(3,)` accepted on a stack `(2, 3)` | `ut3_scale` and `__mul__` | seen | seen |
| `f_array_left`: `__array_ufunc__ = None` removed, so numpy broadcasts `s * x` | `UT3Supercores` | seen | - |
| `f_div_float32`: `1.0 / np.asarray(s)` | `__truediv__` | **not seen** | - |
| `f_neg_all_cores`: `-x` negates every TT core | `__neg__` | **not seen** | - |
| `u_stack`: scales lined up wrongly for a stack of two axes | `ut3_unscale_modes` | seen | seen |
| `u_float32`: the result is no longer kept in the lower precision | `ut3_unscale_modes` | **not seen** | **not seen** |
| `u_sizes_check`: check dropped | `unscale_modes` | seen | - |
| `u_backend_check`: scales `(1, N)` broadcast over the modes | `ut3_unscale_modes` | - | seen |
| `d_float32`: zero blocks in double | `ut3_direct_sum` | seen | seen |
| `d_y_first`: the slots of `y` first | both | seen | seen |
| `d_widths`: `nx` and `ny` exchanged in two zero blocks | `ut3_direct_sum` | seen | seen |
| `d_other_wider`: fails when `y` has the wider mode axis | `direct_sum` | seen | - |
| `d_shape_check`: check dropped, so tensors of two shapes are added | `direct_sum` | seen | - |
| `d_masks_prefix`: joined masks moved to the front | `ut3_direct_sum_masks` | seen | seen |
| `d_rank_zero`: an edge of rank 0 gets rank 1 | `ut3_direct_sum_masks` | seen | **not seen** |
| `k_axis_order`: `axis=(1, 0)` taken in the order given, supercores only | `ut3_direct_sum_stack` | seen | seen |
| `k_negative`: `axis=-1` misread, only for a stack of three axes | `stacking._stack_axes` | seen | seen |
| `k_axis_zero`: `axis=0` read as `None` | `stacking._stack_axes` | seen | seen, by one test (mark G6) |
| `k_axis_empty`: `axis=()` read as `None` | `stacking._stack_axes` | seen | seen |
| `k_range_check`: check dropped | `stacking._stack_axes` | seen | seen |
| `k_float32`: identity matrix in double | `ut3_direct_sum_stack` | seen | seen |
| `k_no_stack`: refuses a tensor without a stack | `ut3_direct_sum_stack` | seen | seen |
| `k_masks_order`: first summed axis fastest, masks only | `ut3_direct_sum_stack_masks` | seen | seen |
| `k_both_order`: the same, in supercores and masks | both | seen | seen |

At 12 other seeds the three unseen faults stay unseen. Four of the seen ones were run at those seeds too (`d_rank_zero`, `k_axis_order`, `u_stack`,
`d_masks_prefix`): the files that see them do so at every seed.

### The three that no test saw

**`f_neg_all_cores`.** The two numbers of modes among the inputs of `TestNeg` are 3 and 1, both odd, and `(-1)^d = -1` for both.

```python
x, masks = ref.random_t3(np.random.default_rng(0), shape=(4, 5))     # two modes
ref.dense(x, masks)[0, 0]     # -0.263
ref.dense(-x, masks)[0, 0]    # faulty: -0.263, the tensor unchanged.  Right: +0.263
```

**`f_div_float32`.** Precision is only tested with `s` a single-precision array. A plain number is only tried on a tensor in double.

```python
x, masks = ref.random_t3(np.random.default_rng(0), dtype=np.float32)
(x / 2.0).tt_supercore.dtype  # faulty: float64.  Right: float32
```

**`u_float32`.** In both files the scales are drawn in the precision of `x`. Scales computed in numpy are usually double, and then the library
returns the lower of the two precisions (`_lowest_precision_dtype`).

```python
scales = ut3.PackedVectors(np.ones((3, x.N)), x.shape)               # float64, with the float32 x above
x.unscale_modes(scales).tucker_supercore.dtype                       # faulty: float64.  By the library's rule: float32
```

### The two that only the frontend file saw

```python
ut3_scale((B, G), 0.0)[1][-1]                        # s_zero: faulty: G[-1].  Right: zeros
none, one = (np.zeros((1, 2), bool), np.ones((2, 2), bool)), (np.ones((1, 2), bool), np.ones((2, 2), bool))
ut3_direct_sum_masks(none, one)[0].astype(int)       # d_rank_zero: faulty: [[1 0 1 1]].  Right: [[0 0 1 1]]
```

### Faults added after reading the tests

These were made to try one question each, and are not in the count above.

| Fault | Frontend file | Backend file |
|---|---|---|
| Tucker slots of `y` first inside the supercores of `ut3_direct_sum`, masks unchanged | seen, 12 of 12 seeds | seen, 12 of 12, only by `test_the_slots_of_x_come_first` |
| Tucker slots of the elements reversed inside `ut3_direct_sum_stack`, masks unchanged | seen, 12 of 12 | seen, 12 of 12, only by `test_the_order_of_the_slots` |
| `ut3_direct_sum_masks` uses the first element's masks of `x` for all | seen, 12 of 12 | seen, 12 of 12 |
| `ut3_scale` makes a plain number an array, so single precision is lost | seen, only by `TestNeg`, since `-x` is `x * (-1.0)` | **not seen** |
| `ut3_direct_sum_stack_masks` reads `axis=0` and `axis=()` as `None` | seen | seen, only through `axis=()` |

## 2. The reading

The letters are explained below the table. `X_ab` is the tensor at slots `a`, `b` of the two boundary legs. "Precision" means that both supercores
keep the dtype of the input, which was drawn together with the other argument.

### Frontend file

| Test | What it claims | Marks |
|---|---|---|
| `TestMul.test_definition` | `(x*s)_ab[c] = (s*x)_ab[c] = s[c] X_ab[c]`; precision | |
| `TestMul.test_one_number` | `x*s = s*x = s X` for a float, an int, a numpy number, a 0-d array; `0 x = 0` | |
| `TestMul.test_keeps_...` | `x*s` has the orthonormal cores of `x`, and equal Tucker cores stay equal | A, B, E |
| `TestMul.test_refuses_...` | arrays of shape `(3,)`, `(2,1)`, `(3,2)` on a stack `(2,3)`, a T3 and a list are refused | |
| `TestTruediv.test_definition` | `(x/s)_ab[c] = X_ab[c] / s[c]`; precision | C |
| `TestTruediv.test_one_number` | `x/s = X/s` for a float, an int, a 0-d array | |
| `TestTruediv.test_keeps_...` | as for `*`, with one number for each element | A, B, E |
| `TestTruediv.test_refuses_...` | arrays of shape `(3,)`, `(2,1)` and a T3 are refused as divisors | |
| `TestNeg.test_definition` | `(-x)_ab = -X_ab`; precision | C |
| `TestNeg.test_keeps_...` | as for `*` | A, B, E |
| `TestUnscaleModes.test_definition` | `y_ab[j] = X_ab[j] prod_i scales[i][j_i]`; precision | C |
| `TestUnscaleModes.test_refuses_...` | scales of other mode sizes, width, number of modes, with a stack, or not packed are refused | |
| `TestDirectSum.test_definition` | `(a_x,a_y) Z (b_x,b_y) = a_x X b_x + a_y Y b_y` through the joined masks; `N = max(Nx, Ny)`; precision | A |
| `TestDirectSum.test_refuses_...` | another shape, `d`, or stack is refused | |
| `TestDirectSumStack.test_definition` | the same identity for all elements of the stack; `N` stays; precision | A, E |
| `TestDirectSumStack.test_axes` | the same over chosen axes, the others kept | A, E |
| `TestDirectSumStack.test_refuses_...` | axes 2, -3 and (0, 2) of a stack of two axes are refused | |
| `TestMasksDirectSum.test_definition` | each mask is `(mask of x, mask of y)` | C |
| `TestMasksDirectSum.test_refuses_...` | another `d` or stack is refused | |
| `TestMasksDirectSumStack.test_definition` | each mask is the elements' masks end to end, last axis fastest | E |
| `TestMasksDirectSumStack.test_without_a_stack` | without a stack the masks stay | |
| `TestMasksDirectSumStack.test_refuses_...` | as for the supercores | |

### Backend file

| Test | What it claims | Marks |
|---|---|---|
| `TestUt3Scale.test_definition` | `s[c] X_ab[c]`; precision | |
| `TestUt3Scale.test_one_number` | `s X_ab` for a float and a 0-d array | |
| `TestUt3Scale.test_only_the_last_tt_core_changes` | the Tucker cores, and the TT cores before the last, are those given | B |
| `TestUt3Scale.test_refuses_...` | shapes `(3,)`, `(2,1)`, `(3,2)` on a stack `(2,3)` are refused | |
| `TestUt3UnscaleModes.test_definition` | `X_ab[j] prod_i scales[i, j_i]`; the TT cores are those given; precision | A, B, C |
| `TestUt3UnscaleModes.test_refuses_...` | scales not of shape `(d, N)`, ragged cores, cores that do not fit are refused | |
| `TestUt3DirectSum.test_definition` | `(a_x,a_y) Z (b_x,b_y) = a_x X b_x + a_y Y b_y`; precision | |
| `TestUt3DirectSum.test_the_slots_of_x_come_first` | the same identity with `x`, `y` and the sum read through masks and joined masks | F |
| `TestUt3DirectSum.test_refuses_...` | another `N`, `d` or stack is refused | |
| `TestUt3DirectSumStack.test_definition` | the same identity for all elements of the stack; precision | E |
| `TestUt3DirectSumStack.test_axes` | the same over chosen axes, the others kept | E |
| `TestUt3DirectSumStack.test_the_order_of_the_slots` | the same identity read through masks | E, F |
| `TestUt3DirectSumStack.test_refuses_...` | axes 2, -3 and (0, 2) of a stack of two axes are refused | |
| `TestUt3DirectSumMasks.test_definition` | each mask is `(mask of x, mask of y)`, boolean | |
| `TestUt3DirectSumMasks.test_refuses_...` | another `d` or stack is refused | |
| `TestUt3DirectSumStackMasks.test_definition` | each mask is the elements' masks end to end, last axis fastest, boolean | E |
| `TestUt3DirectSumStackMasks.test_without_a_stack` | without a stack the masks stay | |
| `TestUt3DirectSumStackMasks.test_refuses_...` | as for the supercores | |

### The marks

**A. Several claims in one test: 7 tests.** The definitions that also assert precision alone are not counted.

- The three `test_keeps_...`: orthonormal cores, and tied factors. Their docstring says "Only the last TT core changes", which they do not check:
  `f_neg_all_cores` changes the sign of every TT core and passes `TestNeg.test_keeps_...`.
- `TestDirectSum.test_definition`, `TestDirectSumStack.test_definition` and `test_axes`: the tensor, the width `N`, the precision.
- `TestUt3UnscaleModes.test_definition`: the tensor, the TT cores, the precision.

**B. A correct implementation could fail: 5 tests, all borderline.** Each holds the function to one representation.

- The three `test_keeps_...`, for the tied factors only. The orthogonality is in the frontend signature. That tied factors stay tied is said only in
  the docstring of the backend's `ut3_scale`, and not by the frontend's `*`, `/` or `-`. If it is meant, it belongs there too.
- `TestUt3Scale.test_only_the_last_tt_core_changes` and the TT cores in `TestUt3UnscaleModes.test_definition`. Both are stated beside the return
  type ("the last TT core times s", "the TT supercore as given"), so I would keep them.

I found no comparison of bits, nothing read from padding, no use of the ragged layer. The errors are matched by type and by a name.

**C. An input that cannot show the mistake it is there for: 5 tests.**

- `TestNeg.test_definition`: the docstring says a sign in every core would be caught. It is not, since every input has 3 modes or 1. An input with
  two modes would catch it.
- `TestTruediv.test_definition`, row "single precision": it shows an array `s`, and not a plain number. For `*` the same case is caught only by way
  of `TestNeg`.
- `TestUnscaleModes.test_definition` and `TestUt3UnscaleModes.test_definition`, row "single precision": the scales are single too, so the rule
  for two precisions is never used.
- `TestMasksDirectSum.test_definition`, rows "a wide mode axis" and "single precision": masks have neither a mode axis nor a precision, so these rows
  are "no stack" and a one-axis stack again.

**D. Something the test proves for itself: 2, the module docstrings.** Both say that agreement at random closing vectors gives agreement for every `a` and
`b` with probability one. This holds: the difference is bilinear in the two vectors, and a nonzero polynomial vanishes on a set of measure zero.
It holds for each stack element, which has its own vectors. The backend file goes on to "through any masks", and shows it at one random draw of masks.
That is evidence and not a proof, but it caught both reordering faults at all 12 seeds.

**E. A helper I had to study: 3 helpers.** Counted by helper; the table marks the 10 tests that use one.

- `joined`, which is in both files. The order of the loop decides which axis varies fastest, and the callers pass `axes` for vectors but `1 + k` for
  masks. It took a worked example with a stack `(2, 3)` to believe.
- The pair `left_orthogonal_and_tied` and `assert_left_orthogonal_and_tied`, which needs `ref.tied` and `ref.orthogonal_t3` as well, and the fact that equal blocks
  get equal QR factors. Counted once.

**F. A claim made twice: 2 tests, both in the backend file.** `test_the_slots_of_x_come_first` and `test_the_order_of_the_slots` repeat the
identity of `test_definition`, whose joined closing vectors already show the order on the legs. What they add is the order on the inner edges, and
nothing else in the file sees that (the first two faults added after reading), so neither can go.

**G. A claim I expected and did not find: 7.**

1. `x * s`, `x / s`, `-x` for an even number of modes.
2. A plain number keeps single precision, for `x / s` and for `ut3_scale`.
3. `unscale_modes` with scales in another precision than `x`, in both files.
4. `ut3_scale` with `s = 0`, in the backend file.
5. `ut3_direct_sum_masks` with an edge of rank zero, in the backend file.
6. `ut3_direct_sum_stack_masks` with `axis=0`, in the backend file. Under `k_axis_zero` this function is wrong too, and its own class stays green.
7. A repeated axis. `x.direct_sum_stack((0, 0))` is accepted and sums the axis once, where numpy raises. Nothing says which is meant to a user.

### Noticed in the library

- **Precision follows two rules.** With `x` in single precision, `unscale_modes` with scales in double stays single, while `x * s` with a stack of
  doubles, a 0-d array or a `np.float64` gives a Tucker supercore in single and a TT supercore in double. No signature or docstring says which is
  meant. The tests' "in the precision of x" is true only because they draw `s` in that precision.
- **`x.direct_sum_stack(0.7)` is accepted** and read as axis 0.

### Lines

| File | Helpers | Tests | Whole file |
|---|---|---|---|
| frontend | 44 | 170 | 338 |
| backend | 29 | 142 | 277 |

Helpers are the module's functions and the methods that are not tests, `setUp` left out; tables of inputs, imports and blank lines between are in
neither column.
