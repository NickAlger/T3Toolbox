# Check of the tests of `widened`, `narrowed`, `resize`

Files: `tests/uniform/test_widths.py` (16 tests), `tests/uniform/test_backend_widths.py` (11 tests). The faults were written before either was opened. The writer's
report, `widths.md`, was not read.

In short: 36 faults, 5 seen by no test. Both files pass on the unchanged copy, at 40 other seeds, and on three changes that a correct library may make.

## 1. The faults

Each was tried on its own copy of the package, with a check that it changes a result or a refusal on a valid input. **yes**: a test failed. **no**: none did. **-**: that file
does not reach the code (the frontend has its own `narrowed`; the backend does not call the frontend).

| Fault | Where | What | Frontend file | Backend file |
|---|---|---|---|---|
| `wid_front_tucker` | `ut3_widened` | new Tucker slots go in front, in both arrays | yes | yes |
| `wid_front_tt` | `ut3_widened` | new TT slots go in front | yes | yes |
| `wid_left_copies` | `ut3_widened` | new slots on the left axis of the TT cores repeat the last one; only the left leg shows it | no (a) | yes |
| `wid_tucker_copies` | `ut3_widened` | new rows of the Tucker cores repeat the last one; the TT cores are zero there | no (a) | **no** |
| `wid_early_return` | `ut3_widened` | returns early if either width stays, not both | yes | yes |
| `wider_r_clamped` | `_wider` | an `r` below the present one is ignored, not refused | yes | yes |
| `wm_edge_mode` | `ut3_widened_masks` | new TT slots are real where the last slot is | yes | yes |
| `wm_from_ranks` | `ut3_widened_masks` | masks made anew from the ranks: gaps are closed | yes | yes |
| `nar_right_leg_unchecked` | `ut3_narrowed` | the right leg is left out of the check for real slots | - | yes |
| `nar_first_element` | `ut3_narrowed` | the check reads the first stack element | - | yes |
| `nar_first_axis` | `ut3_narrowed` | with two stack axes, the check reads element 0 of the second | - | **no** |
| `nar_counts_ranks` | `ut3_narrowed` | the check compares the rank with the width, not the slots | - | yes |
| `nar_zero_is_none` | `ut3_narrowed` | width 0 is read as `None` (`n or n0`) | - | **no** |
| `nar_upper_dropped` | `ut3_narrowed` | a width above the present one is ignored | - | yes |
| `nar_negative` | `ut3_narrowed` | a negative width counts from the back | - | yes |
| `nar_rebalanced` | `ut3_narrowed` | Tucker cores times 2, TT cores times 1/2 | - | yes |
| `res_junk_in_new` | `ut3_resized` | an edge that grows takes in what its padding held | yes | yes |
| `res_prefix` | `ut3_resized` | the new masks are prefix masks | yes | yes |
| `res_shrink_keeps_last` | `ut3_resized` | an edge that shrinks keeps its last real slots | yes | yes |
| `res_grows_from_end` | `ut3_resized` | an edge grows into the last of its padding | yes | yes |
| `res_first_element` | `ut3_resized` | ranks given for each element: those of the first are used | yes | yes |
| `res_stack_transposed` | `ut3_resized` | ranks for a stack with two axes are read in the other order | yes | yes |
| `res_per_edge_on_stack` | `ut3_resized` | one rank for each edge fails on a stack | yes | yes |
| `res_all_not_any` | `ut3_resized` | refused only if all ranks are above the width | yes | yes |
| `res_negative` | `ut3_resized` | negative ranks pass | yes | yes |
| `res_keeps_legs` | `ut3_resized` | the new ranks of the two legs are ignored | yes | yes |
| `res_never_grows_zero` | `ut3_resized` | an edge of rank 0 stays at rank 0 | **no** | **no** |
| `fres_group_unchecked` | `resize` | two ranks for one sharing group pass | yes | - |
| `fres_tied_unchecked` | `resize` | factors that are not tied pass in safe mode | yes | - |
| `fres_none_closes_legs` | `resize` | `masks=None` takes slot 0 of each leg only as real | yes | - |
| `fnar_r_upper` | `_narrower` | an `r` above the present one is ignored | yes | - |
| `fnar_float` | `_narrower` | width 2.7 is read as 2 | **no** | - |
| `fmn_left_leg` | `UT3Masks.narrowed` | the left leg is left out of the check for real slots | yes | - |
| `fmn_first_element` | `UT3Masks.narrowed` | the check reads the first stack element | yes | - |
| `fmn_counts` | `UT3Masks.narrowed` | the check compares the rank with the width | yes | - |
| `fmn_upper` | `UT3Masks.narrowed` | a width above the present one is ignored | yes | - |

(a) Rightly not seen there: with masks, those slots are padding.

`res_grows_from_end` is seen by one test in each file only, `test_prefix_masks_stay_prefix_masks`.

Allowed changes, on which both files pass, as they should: junk in the new slots of `UT3Supercores.widened`; junk in all the padding that `ut3_resized` returns; a nudge of
1e-15 in what `ut3_narrowed` and `ut3_resized` return.

### Those no test saw

`B`, `G` are the two supercores, all ones; `n`, `r` the two masks.

**`nar_first_axis`.** The worst of the five: a real slot is dropped without an error.

```python
n, r = np.ones((2, 2, 2, 1), bool), np.ones((3, 2, 2, 3), bool);  r[..., 2] = False
r[1, 0, 1] = [True, False, True]                                  # stack element (0, 1), bond 1
ut3_narrowed((np.ones((2, 2, 2, 1, 3)), np.ones((2, 2, 2, 3, 1, 3))), (n, r), r=2)
# fault: returns, with [1, 0] at that edge.     right: ValueError, TT edge 1 has a real slot past the width 2
```

`test_a_real_slot_is_not_dropped` has a stack with one axis. With `stack=(2, 3)` in place of `stack=(2,)` it sees the fault, and passes on the unchanged copy (42 subtests, about
a second). The frontend test of the same name has the same gap.

**`res_never_grows_zero`.** No input of either file has an edge at rank 0 before the call; the 'rank 0' case shrinks to it.

```python
masks = ut3.UT3Masks(np.array([[1, 0], [0, 0]], bool), np.array([[1, 0], [0, 0], [1, 0]], bool))      # Tucker ranks 1, 0; TT ranks 1, 0, 1
ut3.resize(ut3.UT3Supercores(np.ones((2, 2, 3)), np.ones((2, 2, 2, 2)), (3, 3)), masks, (1, 2), (1, 2, 1))[1]
# fault: ranks (1, 0), (1, 0, 1).               right: (1, 2), (1, 2, 1)
```

**`nar_zero_is_none`.** The backend says that a width is "between 0 and the present ones".

```python
n, r = np.zeros((2, 4), bool), np.ones((3, 1), bool)
ut3_narrowed((np.ones((2, 4, 3)), np.ones((2, 1, 4, 1))), (n, r), n=0)[0]
# fault: shapes (2, 4, 3), (2, 1, 4, 1).        right: (2, 0, 3), (2, 1, 0, 1)
```

**`wid_tucker_copies`.** The tensor is right, and the docstring's "zero slots appended to every Tucker and TT edge" is not. See mark D.

```python
ut3_widened((np.ones((2, 2, 3)), np.ones((2, 2, 2, 2))), n=3)[0][0]
# fault: last row [1, 1, 1].                    right: [0, 0, 0]
```

**`fnar_float`.** Minor: only a comment in the code states it.

```python
ut3.UT3Supercores(np.ones((2, 3, 3)), np.ones((2, 1, 3, 1)), (3, 3)).narrowed(n=2.7).n
# fault: 2.                                     right: TypeError
```

## 2. The reading

Letters are the marks explained below the tables.

### `test_widths.py`

| Test | Its claim in one line | Marks |
|---|---|---|
| `TestSupercoresWidened.test_definition` | at widths (n, r), the real blocks of every element are those of `x`; a width not given stays | |
| `TestSupercoresWidened.test_refusals` | n' < n or r' < r: `ValueError` | C1 |
| `TestSupercoresNarrowed.test_definition` | where the dropped slots are padding, the real blocks are those of `x`, at widths (n, r) | |
| `TestSupercoresNarrowed.test_refusals` | n' > n, r' > r or a negative width: `ValueError` | |
| `TestMasksWidened.test_definition` | the set of real slots is the same, at widths (n, r) | |
| `TestMasksWidened.test_refusals` | n' < n or r' < r: `ValueError` | C1 |
| `TestMasksNarrowed.test_definition` | the set of real slots is the same, at widths (n, r) | |
| `TestMasksNarrowed.test_a_real_slot_is_not_dropped` | one real slot at or past the new width, at any edge of any element: `ValueError` | B1, C2 |
| `TestMasksNarrowed.test_refusals` | n' > n, r' > r or a negative width: `ValueError` | |
| `TestResize.test_definition` | edge `i` has rank k_i; its first min(k_i, rank) real slots hold the entries of `x`, its other real slots zero | C3, E |
| `TestResize.test_masks_none` | the same with `masks=None`, every slot real | E |
| `TestResize.test_growing_keeps_the_tensor` | k ≥ rank at every edge: the same tensor, for closing vectors a, b | F1 |
| `TestResize.test_prefix_masks_stay_prefix_masks` | prefix masks in, prefix masks out | |
| `TestResize.test_sharing` | with tied factors and equal ranks in a group, the definition holds, and the group has one mask and one factor | A, E, F2 |
| `TestResize.test_tied_factors_are_checked` | B_2 ≠ B_0 in one element: `ValueError` in safe mode, no error in unsafe mode | A, G3 |
| `TestResize.test_structural_refusals` | a rank below 0 or above the width, ranks of a wrong shape, or two ranks in a group: `ValueError` in both modes | |

### `test_backend_widths.py`

| Test | Its claim in one line | Marks |
|---|---|---|
| `TestUt3Widened.test_definition` | the old entries stay in place, and the tensor closed with (a, a'), (b, b') is that of the input closed with a, b | A, D |
| `TestUt3Widened.test_refusals` | n' < n or r' < r: `ValueError` | C1 |
| `TestUt3WidenedMasks.test_definition` | the set of real slots is the same, at widths (n, r) | |
| `TestUt3WidenedMasks.test_refusals` | n' < n or r' < r: `ValueError` | C1 |
| `TestUt3Narrowed.test_definition` | the same real slots and the same real blocks, at widths (n, r) | |
| `TestUt3Narrowed.test_a_real_slot_is_not_dropped` | one real slot at or past the new width, at any edge of any element: `ValueError` that names the edge | B2, C2 |
| `TestUt3Narrowed.test_refusals` | n' > n, r' > r or a negative width: `ValueError` | |
| `TestUt3Resized.test_definition` | as in the frontend | C3, E |
| `TestUt3Resized.test_growing_keeps_the_tensor` | as in the frontend | F1 |
| `TestUt3Resized.test_prefix_masks_stay_prefix_masks` | as in the frontend | |
| `TestUt3Resized.test_refusals` | a rank below 0 or above the width, or ranks of a wrong shape: `ValueError` | |

### The marks

**A. Several claims (3 tests).**
- `TestUt3Widened.test_definition`: the entries, and the tensor. Both are needed as it stands; with D done they become one.
- `test_sharing`: the definition, one mask in the group, one factor in the group (see F2).
- `test_tied_factors_are_checked`: a refusal in safe mode, and none in unsafe mode. A natural pair.

**B. A correct implementation could fail (2 tests).**
- B1. `assertRaisesRegex(ValueError, 'real slots')` is the wording of an error. The input is wrong in one respect only, so the type alone would do.
- B2. `'%s edge %d'` (`Tucker edge 1`) is milder: it is what the error names, though in one spelling.

**C. An input that cannot show the mistake (3 marks, 8 tests).**
- C1, four tests. With the library's own check of the widths taken out (`_wider`), `np.pad` still raises `ValueError` for a negative amount. So these show that something refuses, not that
  the library does. They do catch a width that is ignored (`wider_r_clamped`). No change needed.
- C2, two tests. A stack with one axis: `nar_first_axis` above.
- C3, two tests. The ranks grow, shrink and go to 0, but no input has an edge at rank 0 to start from: `res_never_grows_zero` above.

**D. An argument that does not hold (1).** The head of the backend file says that every slot of the result of `ut3_widened` is real, "whose new slots are therefore zero". The test shows that the
tensor is the same, which does not give that: a path through a new slot vanishes if either the Tucker row or the TT slot is zero. `wid_tucker_copies` is the example. If zero slots are
meant, as the docstring says, comparing the new entries with zero is direct and shorter than closing the legs with vectors.

The other arguments hold. Equal real blocks do give the same tensor, open legs and orthogonality (`assert_same_t3`). One random pair of closing vectors is enough: two different multilinear
functions agree on a set of measure zero.

**E. A helper to study (1).** `assert_resized` (13 lines, used by three tests), and the same lines written into the backend's `test_definition`. The reshape and broadcast of `k`, the running count
that finds the first k real slots, and two sets of real slots have to be worked out before the claim is clear. It is correct, and its docstring says the claim well. The other helpers read at sight.

**F. A claim made twice (2 marks, 3 tests).**
- F1. `test_growing_keeps_the_tensor`, in each file, follows from `test_definition`, and every fault it saw was seen there too. It is the plainer statement of the two, which may be reason enough
  to keep it.
- F2. The last assertion of `test_sharing`, that the two factors are equal, follows from `assert_resized` with a tied input and equal masks. The equality of the masks does not follow.

**G. Expected and not found (6).**
- G1. Width 0. The layers disagree: `x.narrowed(n=0)` and `masks.narrowed(n=0)` raise ("at least 1"), `ut3_narrowed(..., n=0)` returns arrays of width 0. The signatures say only "at most the
  present one". A question about the library before it is one about the tests.
- G2. Masks that do not fit the arrays, such as those of `x` before it was widened. `resize`, `ut3_resized` and `ut3_narrowed` all refuse them (tried by hand); neither file says so.
- G3. In unsafe mode with untied factors, that `resize` computes the right thing. The test only sees that it returns. It does compute it (tried by hand).
- G4. Where the new slots go when there are gaps. The docstring of `ut3_resized` says "the first of its padding". Only the case of prefix masks is tested, which is all the signature states.
- G5. A sharing group of three modes.
- G6. A width or a rank that is not an integer. Widths raise `TypeError`. **A rank of 2.5 is accepted by `resize` and gives 3 real slots.**

### Lines

| File | Helpers | Tests |
|---|---|---|
| `test_widths.py` | 40 | 152 |
| `test_backend_widths.py` | 29 | 126 |

Counted from `def` to the last line, without `setUp`. `masks_at`, `with_room`, `assert_same_t3` and `assert_same_slots` stand in both files, nearly the same.

### Other seeds

Both files pass at 40 other seeds. Six of the `ut3_resized` and `resize` faults were run at 15 seeds, and each was seen at every one. The copies, `plant.py`, `demo.py`, `unseen.py` and `probe.py` are in
`/media/nick/Expansion/t3toolbox_work/scratch/k83_check`.
