# Check of the tests of `zeros`, `ones`, `randn`

Files: `tests/uniform/test_constructors.py` and `tests/uniform/test_backend_constructors.py`, 10 tests each. The faults were written before either file was opened; the writer's
report, `constructors.md`, was read after that, with the tests.

In short: 30 faults, 3 seen by no test. Both files pass on the unchanged library, and on four changes that a correct library may make. The tests of `randn` also pass at 40 other
seeds. Five more faults, planted after the reading to try particular marks, also pass unseen; they are counted apart.

## 1. The faults

Each was tried on its own copy of the package, with a check that it changes a result or a refusal on a valid call. **yes**: a test failed. **no**: none did. **-**: the backend file
does not reach the frontend. "Where" is in `ut3_constructors.py`, except the last three, in `uniform/tucker_tensor_train.py`.

| Fault | Where | What | Frontend file | Backend file |
|---|---|---|---|---|
| `edge_resize` | `_broadcast_ranks` | one rank for each edge is spread wrongly over a stack (`np.resize`) | yes | yes |
| `full_fortran` | `_broadcast_ranks` | ranks for a stack with two axes are read in the other order | yes | yes |
| `full_wrong_stack` | `_broadcast_ranks` | rank arrays of another stack are refitted, not refused | yes | yes |
| `negative_unchecked` | `_broadcast_ranks` | negative ranks pass | yes | yes |
| `negative_first_only` | `_broadcast_ranks` | only the first edge is checked for a negative rank | yes | yes |
| `float_truncated` | `_broadcast_ranks` | rank 2.7 is read as 2 | yes | yes |
| `rank0_is_1` | `_broadcast_ranks` | rank 0 becomes 1 | yes | yes |
| `scalar_tt_closes_legs` | `_ut3_constant` | one number for all TT ranks gives boundary legs of rank 1 | yes | yes |
| `right_leg_closed` | `_ut3_constant` | the right leg always has rank 1 at most | yes | yes |
| `tucker_capped_by_mode` | `_ut3_constant` | a Tucker rank above the mode size is lowered to it | yes | yes |
| `tt_capped_by_left` | `_ut3_constant` | a TT rank above `r[i] n[i]` is lowered to it | yes | yes |
| `r_from_interior` | `_ut3_constant` | the width `r` is taken from the inner bonds: raises where a leg is widest | yes | yes |
| `one_width` | `_ut3_constant` | `n` and `r` are both the larger of the two | yes | yes |
| `tt_masks_suffix_in_stack` | `_ut3_constant` | with a stack, the last slots of a bond are real, not the first | yes | yes |
| `stack_axes_of_1_dropped` | `_ut3_constant` | stack axes of size 1 are lost | **no** | **no** |
| `jax_masks` | `_ut3_constant` | with `use_jax=True` the masks are jax arrays | yes | yes |
| `ones_first_element` | `_ut3_constant` | with two stack axes, ones only at index 0 of the last | yes | yes |
| `randn_tt_shared_over_last_stack_axis` | `_ut3_constant` | the same TT cores along the last stack axis | yes | yes |
| `randn_tucker_shared_over_modes` | `_ut3_constant` | the same Tucker core for every mode | yes | yes |
| `randn_uniform_tt` | `_ut3_constant` | TT entries uniform, with mean 0 and variance 1 | yes | yes |
| `randn_tt_scaled_by_width` | `_ut3_constant` | TT cores divided by the square root of `r` | yes | yes |
| `randn_masks_of_element_0` | `_ut3_constant` | all elements are cut to the ranks of the first: zeros at real slots | yes | yes |
| `randn_boundary_slots_zero` | `_ut3_constant` | the last TT core is zero but at slot 0 of its left bond | yes | yes |
| `randn_reseeds` | `_ut3_constant` | every call seeds the global state itself | yes | yes |
| `randn_private_state` | `_ut3_constant` | the TT cores come from a generator of their own | yes | yes |
| `zeros_tt_none_is_tucker` | `ut3_zeros` | TT ranks not given are the largest Tucker rank | yes | yes |
| `zeros_stack_max` | `ut3_zeros` | ranks for each element are replaced by the largest over the stack | yes | yes |
| `F_scalars_swapped` | `randn` | the two ranks change places when both are one number | yes | - |
| `F_ones_stack_sorted` | `ones` | the stack's axes are sorted by size | **no** | - |
| `F_randn_stack_sorted` | `randn` | the same, unless a rank array carries the stack | **no** | - |

Allowed changes, on which both files pass, as they should: large junk in all the padding; ones as Tucker cores of 2 and TT cores of 1/2; the TT cores drawn before the Tucker cores;
zeros as zero TT cores over Tucker cores of ones.

### Those no test saw

No stack in the tests has an axis of size 1.

    ut3.zeros((4, 6), 2, 2, (1,))[0].stack_shape         # stack_axes_of_1_dropped: ().   Right: (1,)

Every stack with two axes in the tests is `(2, 3)`, which is already sorted. One stack `(3, 2)`, or `(3, 1, 2)`, would show all three faults. It has to be given to `ones`, and to `randn`
with ranks that are one number or one for each edge. For `ut3_ones`, whose stack no rank array confirms, the backend file has the same blind spot.

    ut3.ones((4, 6), (3, 2))[0].stack_shape              # F_ones_stack_sorted: (2, 3).   Right: (3, 2)
    ut3.randn((4, 6), 2, 2, (3, 2))[0].stack_shape       # F_randn_stack_sorted: (2, 3).  Right: (3, 2)

### Planted after the reading

These try the marks below. Neither file sees any of them.

| Fault | What it returns | Right | Mark |
|---|---|---|---|
| `late_first_tt_core_half` | `randn`: the standard deviations of the TT cores are 0.49, 0.97, 1.00 | 1 for each | C |
| `late_antithetic_stack` | `randn`, stack `(2,)`: the TT cores of element 1 are minus those of element 0 | independent | D |
| `late_negative_first_element` | Tucker ranks `[[2, 2], [2, -1], [2, 2]]`, stack `(2,)`: accepted, the -1 becomes rank 0 | `ValueError` | F |
| `late_shape_truncated` | `zeros((4, 5.7, 6))` has shape `(4, 5, 6)` | `TypeError` | G |
| `late_empty_all_but_randn` | the empty stack mended in `zeros` and `ones`: still one expected failure, no notice | a notice | E |

## 2. The reading

The two files make the same claims, test for test. `B, G` are the real blocks of the cores, `k` the rank of an edge.

| Test (frontend; the backend twin has the same method name) | Its claim | Marks |
|---|---|---|
| `TestZeros.test_definition` | `T = 0` with both legs open; `mask = (slot < k)` for the `k` given in each form; `n = max(1, max k)`, `r` likewise, `N = max N_i` | A, I |
| `TestZeros.test_ranks_not_given_are_one` | the same, with `k = 1` for whichever ranks are left out | A |
| `TestZeros.test_refusals` | an error unless the ranks are integers `>= 0` whose shape is `()`, `(edges,)` or `(edges,) + C` | B, F |
| `TestOnes.test_definition` | `T[c, i_1, ..., i_d] = 1` and `k = 1` | A |
| `TestRandn.test_sizes` | masks and widths as for `zeros`; and the entries of `B, G` are pairwise distinct over edges, cores and stack | A, H |
| `TestRandn.test_real_entries_are_standard_normal` | `sup_t abs(F_m(t) - Phi(t)) < 0.03`, for all Tucker entries together and all TT entries together | C, D |
| `TestRandn.test_draws_from_numpys_global_state` | the result is a function of the state of `np.random`, and a call advances the state | |
| `TestRandn.test_refusals` | as for `zeros` | B, F |
| `TestEmptyStack.test_empty_stack` | `C = (0,)` gives an object with stack `(0,)` (expected failure) | E |
| `TestUseJax.test_use_jax` | cores are numpy by default and jax on request; masks are numpy | |

Marks, by the kinds the task names, each counted once though both files have it:

**A claim that a correct implementation could fail (2)**

- **A. The widths.** `assert_sizes` asks for `N = max(shape)` and for `n`, `r` equal to the largest ranks. For `randn` its docstring says so of `n` and `r`. For `zeros` and `ones`, and for `N`
  anywhere, only the docstring of the private `_ut3_constant` does. A constructor that padded `N` further would give the same object and fail. At rank 0 the public text says width 0 and the
  tests ask for 1. Either the docstrings should state the widths, or the tests should ask only that the masks fit. The first looks better: users see the widths. The writer reports the
  gap in the texts too.
- **B. Words in an error.** The refusals must match `'rank|stack_shape'`. It is loose, and names an argument, as the guidance asks. But it does not tell the two rank arguments apart, and three of the
  messages say only "rank spec", so what the docstring claims, "which kind of argument", is about as much as is checked. A small mark.

**An input that cannot show the mistake (4)**

- **C. All cores in one sample.** The normal test pools the cores. The first TT core is 14% of the TT entries and the first Tucker core 21% of the Tucker entries, so a wrong scale in
  one of them is diluted below the bound. With the first TT core halved, the test passes. A test for each core needs about 10000 entries in each, or a wider bound.
  Over a whole pool the smallest scale errors it sees are about 0.88 and 1.13, a little better than the 20% the writer states.
- **E. Three functions under one expected failure.** With `zeros` and `ones` mended and `randn` not, the test is still an expected failure and says nothing. With all three mended it
  does turn red, as it should. One test for each function would show each.
- **I. Rank zero hides the number.** In `'some ranks zero'` bond 2 has rank 0, so the tensor is zero whatever the cores hold, and in `'every rank zero'` the legs are empty and `assert_zero`
  compares nothing. Both cases are there for the masks and widths, and do that (they see `rank0_is_1`). No change needed.
- **J. `x.shape` in the backend file.** `as_t3` puts the test's own `shape` into the object, and `assert_sizes` then compares it with the same `shape`. The line cannot fail there. The mode sizes
  are seen through `x.N` and, for `ones`, the tensor.

**A claim one would expect and does not find (3)**

- **D. Independence.** "Independent standard normal" is checked as "pairwise distinct" and "normal when pooled". An element that is minus another passes both. One line would do: the correlation of two
  stack elements, or of two cores, is small.
- **F. Refusals over a stack.** The negative rank stands in ranks given for each edge. None is given for one stack element only, though the guidance asks that each element be tried, and a check that
  reads element 0 alone passes.
- **G. Refusals of a shape, and any refusal by `ones`.** A mode size that is negative or no integer is refused today and never tried, in any of the functions. `ones` has no test of refusals; a stack that is a number is
  refused by it too.

**A test with several claims (1)**

- **H. `TestRandn.test_sizes`** claims the ranks and widths, and that the draws are distinct. The second is the stronger part and sees four of the faults (cores shared over modes or over the stack, and zeros at real
  slots, twice), but a reader would not look for it under this name. The docstring does say both. A test of its own, on two or three of the cases, would be clearer.

**A bound the test proves for itself.** None. The normal test cites Dvoretzky, Kiefer and Wolfowitz with Massart's constant: `P(sup |F_m - F| > e) <= 2 exp(-2 m e^2)` for independent draws. The use is
right: with `m > 10000` and `e = 0.03` the chance is below `3.1e-8`, so "below 1e-7" holds. The code takes the supremum from one side of each jump only, `i/m` and not `(i-1)/m`. That
makes the statistic smaller by at most `1/m`, which keeps the bound valid. At seed 0 it is 0.012 for the Tucker cores and 0.005 for the TT cores.

**A helper to be studied.** None. **A claim made twice.** None within a file.

**Checked, and in order.** Nothing is read from padding. `len(np.unique(numbers)) == len(numbers)` compares bits, but asks that independent draws differ, which any correct
implementation in double precision does. The classes and `ut3.to_dense` do take a stack `(0,)`, as `TestEmptyStack` says. The backend file uses the frontend classes only to hold arrays for the
reference module.

Lines, without blank ones:

| File | Helpers | Tables of inputs | Tests |
|---|---|---|---|
| `test_constructors.py` | 22 | 29 | 84 |
| `test_backend_constructors.py` | 26 | 29 | 86 |

## 3. What would close the gaps

In order of use for its cost: one stack `(3, 1, 2)` beside `(2, 3)` in the table of ranks and in the test of `ones` (the 3 unseen faults); one negative rank in a stack element other than the first; one
refused shape, with a refusal for `ones`; the correlation of two elements; the normal test core by core.

Scratch: `/media/nick/Expansion/t3toolbox_work/scratch/p56_check`, with the faults as edits (`plant.py`, and `plant_late.py` for the five) and the test output for the 30 faults and 4 allowed changes (`results.txt`).
