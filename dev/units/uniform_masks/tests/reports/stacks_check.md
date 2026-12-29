# Check of the tests of stacks: `stack` and `unstack`

Files: `tests/uniform/test_stacks.py` (10 tests) and `tests/uniform/test_backend_stacks.py` (9 tests). All pass on the library as it is, and at 40 other sets of seeds.

30 faults were planted, before the tests were opened. **11 are seen by neither file.** Four of those need only one more stack shape, `(1, 2, 3)`, in the list `STACKS` (tried, see below).

After the first run two faults were narrowed, because the tests saw them only through a side effect of my edit: f03 also changed the error for an empty tuple, and f05 also changed the error of `UT3Masks.stack`. The table is of the narrowed ones.

## 1. The faults

Files: X `uniform/tucker_tensor_train.py`, M `uniform/masks.py`, O `backend/algebra/ut3_operations.py`, K `backend/algebra/ut3_masking.py`, S `backend/algebra/stacking.py`. A dash means that the fault does not reach what that file tests.

| | What is wrong | Where | Frontend file | Backend file |
|---|---|---|---|---|
| f01 | the elements get `shape = (N, ..., N)` | X `unstack` | seen | - |
| f02 | the mode sizes of the elements are not compared | X `stack` | seen | - |
| f03 | the layouts are compared in the first branch of a nested tuple only | X `stack` | **no** | - |
| f04 | the mode sizes are compared up to their order | X `stack` | **no** | - |
| f05 | a bundled `UniformTuckerTensorTrain` is taken, and its masks are lost | M `_all_of` | **no** | - |
| f06 | the axes of the stack in reverse order | O `ut3_unstack` | seen | seen |
| f07 | at most two axes are unstacked | K `ut3_unstack_masks` | **no** | **no** |
| f08 | the axes of the stack in reverse order | O `ut3_stack` | seen | seen |
| f09 | the new axes go after a stack that the elements have | O `ut3_stack` | seen | no (its docstring says unstacked elements) |
| f10 | narrower masks are widened, not refused | M `stack` | seen | - |
| f11 | narrower cores are widened, not refused | X `stack` | seen | - |
| f12 | the real slots are moved to the front: same ranks, other slots | K `ut3_stack_masks` | seen | seen |
| f13 | without a stack, a tuple of one | X `unstack` | seen | - |
| f14 | without a stack, a tuple of one | K `ut3_unstack_masks` | seen | seen |
| f15 | one bare element gets a stack `(1,)` | X `stack` | seen | - |
| f16 | one bare element raises | K `ut3_stack_masks` | seen | seen |
| f17 | a list is not a branch | S `_is_branch` | **no** | **no** |
| f18 | an axis of size 1 is not unstacked | O `ut3_unstack` | **no** | **no** |
| f19 | a leading stack axis of size 1 is lost | K `ut3_stack_masks` | **no** | **no** |
| f20 | with one mode, the mode axis is lost | O `ut3_stack` | **no** | **no** |
| f21 | an edge of rank zero becomes all real | K `ut3_stack_masks` | **no** | **no** |
| f22 | a stack with an axis of size 0 is refused | O `ut3_unstack` | **no** | **no** |
| f23 | the masks come back as integers | K `ut3_stack_masks` | seen, by the constructor of `UT3Masks` | no |
| f24 | the arguments are not matched with their types | K `ut3_unstack_masks` | - | seen, only by the name in the message |
| f25 | the arguments are not matched with their types | O `ut3_unstack` | - | seen, only by the name in the message |
| f26 | the depth of a tree is counted up to two | O `tree_depth_of_tree_over_leaf` | **no** | **no** |
| f27 | branches of different lengths are cut to the shortest | S `stack` | seen | seen |
| f28 | in a stack with two axes, all elements of a row get the masks of its first | M `unstack` | seen | - |
| f29 | nothing to stack: `IndexError` in place of `ValueError` | M `_all_of` | seen | - |
| f30 | narrower cores are padded, not refused | O `ut3_stack` | seen, by an `AttributeError` of my edit | seen |

### What no test saw

`x`, `y` and their masks `a`, `b` are from `random_t3` with the default shape `(4, 5, 6)`, `n = 4`, `r = 5`, unless said otherwise. The faulty results are from running the copies.

| | Input | The faulty copy returns | Right |
|---|---|---|---|
| f03 | `UT3Supercores.stack(((x, x), (x, y)))`, `y.shape = (4, 5, 7)`, one `N` | a stack of shape `(4, 5, 6)`: `y` has lost a slice | `ValueError` |
| f04 | `UT3Supercores.stack((x, y))`, `y.shape = (5, 4, 6)`, one `N` | a stack of shape `(5, 4, 6)`: `x` is another tensor | `ValueError` |
| f05 | `UT3Supercores.stack((t, t))`, `t` a `UniformTuckerTensorTrain` | a `UT3Supercores` with stack `(2,)`; the masks are gone without a word | `TypeError` |
| f07 | `ut3_unstack_masks(a.data)`, stack `(2, 3, 2)` | leaves of shapes `(3, 2, 4)`, `(4, 2, 5)`; the frontend raises `TypeError` | leaves `(3, 4)`, `(4, 5)` |
| f17 | `UT3Supercores.stack([x, y])` | `AttributeError`; `ut3_stack` of a list returns it unstacked | a stack `(2,)`, as with a tuple |
| f18 | `ut3_unstack(x.supercores)`, stack `(1,)` | the pair itself, `(3, 1, 4, 7)`, `(3, 1, 5, 4, 5)`; the frontend raises | a tuple of one pair, `(3, 4, 7)`, `(3, 5, 4, 5)` |
| f19 | `UT3Masks.stack((a,)).stack_shape` | `()` | `(1,)` |
| f20 | `ut3_stack((x.supercores, y.supercores))`, `shape = (4,)` | `(2, 4, 4)`, `(2, 5, 4, 5)` | `(1, 2, 4, 4)`, `(1, 2, 5, 4, 5)` |
| f21 | `UT3Masks.stack((a, b)).tucker_ranks[:, 0]`, where `a.tucker_ranks = (0, 2, 3)` | `[4 2 3]` | `[0 2 3]` |
| f22 | `x.unstack()`, stack `(0,)` | `ValueError` | `()` |
| f26 | `ut3_stack(((t1, t2, t3), (t4, t5, t6)))`, each `t` a pair of elements | a tuple of two pairs, each stacked on two axes only: `(3, 2, 3, 4, 7)`, `(3, 2, 3, 5, 4, 5)` | one pair, `(3, 2, 3, 2, 4, 7)`, `(3, 2, 3, 2, 5, 4, 5)` |

How much each matters differs. f03, f04 and f05 are silent wrong answers from a check that got weaker. f07, f18, f19, f20, f21 and f26 are wrong on ordinary inputs. f22 is a rare input. f17 is about a form that no signature states: they say "a nested tuple", while the error of `_all_of` says "in a tuple or a list", and lists do work.

**One line covers four of them.** With `(1, 2, 3)` added to `STACKS` and `(((a, b, c), (d, e, f)),)` to `trees`, in copies of both files, the tests pass on the library, and each file fails on f07, f18, f19 and f26.

**Two are seen only by a name.** In f24 and f25 the lower function `stacking.unstack` still raises `ValueError` for the two stacks of the test. The test fails only because that message says `unstack` and not `ut3_unstack`. What the lost match really lets through is not tried: `ut3_unstack((B[:2], G))` with `d = 3` returns elements with 2 Tucker cores and 3 TT cores, and `ut3_unstack_masks((mn, mr[:3]))` elements with 3 rows of bond masks where 4 are needed. Both are refused by the library as it is.

## 2. The reading

`c` runs over the places of the stack `C`; `X[:, c]` is element `c` of an array and `tree[c]` the entry of the nested tuple. Letters refer to the marks below.

### `test_stacks.py`

| Test | Its claim in one line | Marks |
|---|---|---|
| `TestSupercoresUnstack.test_definition` | `x.unstack()[c]` has the real blocks, shape and widths of `x[:, c]`, for `C = (), (3,), (2, 3)` | G1 |
| `TestSupercoresStack.test_definition` | `stack(tree)[:, c]` has the real blocks, shape and widths of `tree[c]`, for the same `C` | G1, G2 |
| `TestSupercoresStack.test_elements_with_a_stack` | for elements with stack `(2,)`: `stack(xs)[:, k, c] = xs[k][:, c]` | B2 |
| `TestSupercoresStack.test_refuses_elements_of_different_layouts` | `stack((x, x, y))` raises if `y` differs in one of: a mode size, `d`, `N`, `n`, `r`, stack | C1, G4 |
| `TestSupercoresStack.test_refuses_what_is_not_a_stack` | uneven or empty nesting raises `ValueError`; masks among the elements raise `TypeError` | A1, G5 |
| `TestMasksUnstack.test_definition` | `masks.unstack()[c] = masks[:, c]`, slot by slot | G1 |
| `TestMasksStack.test_definition` | `stack(tree)[:, c] = tree[c]`, slot by slot | G1, G3 |
| `TestMasksStack.test_elements_with_a_stack` | for elements with stack `(2,)`: `stack(ms)[:, k, c] = ms[k][:, c]` | B2 |
| `TestMasksStack.test_refuses_elements_of_different_layouts` | `stack((m, m, m'))` raises if `m'` differs in one of: `d`, `n`, `r`, stack | C1 |
| `TestMasksStack.test_refuses_what_is_not_a_stack` | uneven or empty nesting raises `ValueError`; cores among the elements raise `TypeError` | A1 |

### `test_backend_stacks.py`

| Test | Its claim in one line | Marks |
|---|---|---|
| `TestUt3Unstack.test_definition` | `ut3_unstack((B, G))[c] = (B[:, c], G[:, c])`, in shape and at the real slots | G1 |
| `TestUt3Unstack.test_refuses_two_stacks` | `B` with stack `(2, 3)` and `G` with `(3, 2)` raise | B1, G7 |
| `TestUt3Stack.test_definition` | `ut3_stack(tree)[:, c] = tree[c]`, in shape and at the real slots | G1, G2 |
| `TestUt3Stack.test_refuses_elements_that_do_not_fit` | elements of another `d`, `N`, `n` or `r` raise; so does uneven nesting | A1 |
| `TestUt3UnstackMasks.test_definition` | `ut3_unstack_masks((mn, mr))[c] = (mn[:, c], mr[:, c])` | G1 |
| `TestUt3UnstackMasks.test_refuses_two_stacks` | `mn` with stack `(2, 3)` and `mr` with `(3, 2)` raise | B1, G7 |
| `TestUt3StackMasks.test_definition` | `ut3_stack_masks(tree)[:, c] = tree[c]` | G1, G3, G6 |
| `TestUt3StackMasks.test_refuses_elements_that_do_not_fit` | elements of another `d`, `n` or `r` raise; so does uneven nesting | A1 |
| `TestTreeDepthOfTreeOverLeaf.test_definition` | the depth of a tree above leaves that are flat tuples, of 2 or 4 arrays, is 0, 1, 2 | G1 |

### The marks

**A. Several claims (4 tests).**

- A1. The two `test_refuses_what_is_not_a_stack` hold "the nesting is uneven", "there is no element" and "an element has another class". The two backend `test_refuses_elements_that_do_not_fit` hold "the arrays differ in size" and "the nesting is uneven". Each part is a plain table and its subtests are named, so this costs little; the `TypeError` would read better as a test of its own.

**B. A claim that a correct implementation could fail (4 tests).**

- B1. The two `test_refuses_two_stacks` need the function's own name in the message. A version that left this refusal to `stacking.unstack` would refuse as well, and fail. The guidelines do allow a test to ask which function is named, so this is mild. These two tests also have no docstring.
- B2. The two `test_elements_with_a_stack` claim what is not stated. `ut3_stack` and `ut3_stack_masks` say that the elements are unstacked; the frontend docstrings say only "the inverse of `unstack`", whose elements have no stack; the frontend's error speaks of "one stack". The behaviour is sensible (new axes first) and the test caught f09. Either the docstrings should say it, or it is not a claim to test.

**C. An input that cannot show the mistake (2 tests).**

- C1. In the two `test_refuses_elements_of_different_layouts` the odd element is last in a flat tuple. A check that reads part of a nested tuple passes (f03). `((x, x), (x, y))` shows it.

I ran the other inputs, and they do what they are there for. In 400 draws of six elements, one had two elements with an equal mask array; there were always gaps, and at least 5 of the 6 rank patterns differed. At the seeds used, all six differ. In each refusal the arrays differ in the one respect named.

**D. A bound or an identity that the test proves for itself.** None.

**E. A helper to study (1).**

- E1. `trees` pairs `STACKS` with three hand-made nestings by position, and the caller then relies on `np.ndindex` running in the same order as the leaves. It is explained in its docstring and is right, but it is the one place where I had to stop. The other helpers read at once.

**F. A claim made twice.** None within a file. The two files state the same definitions for their two layers, as the guidelines ask.

**G. Expected and not found (8).**

- G1. A stack with three axes, or with an axis of size 1 (f07, f18, f19, f26). An empty stack is the same kind of gap, and a small one (f22).
- G2. One mode (f20).
- G3. An edge of rank zero (f21).
- G4. Mode sizes that are the same up to order (f04). The case tried changes a size to one that does not occur otherwise.
- G5. The refusal of a bundled `UniformTuckerTensorTrain`, which the docstring of `_all_of` gives as its reason (f05).
- G6. That `ut3_stack_masks` returns boolean arrays (f23). `assert_array_equal` takes 1 for `True`, but integer masks used as an index pick other slots.
- G7. The other misfits that the unstacking functions refuse: `d` and `n` of the two supercores, and `d + 1` rows of bond masks (f24, f25).
- G8. A list in place of a tuple (f17), if lists are meant to be taken. That is a question for the docstrings first.

### Noticed in the library, not part of the tests

- `ut3_stack` and `ut3_stack_masks` have no check of their own for elements of different sizes. The `ValueError` is numpy's ("inhomogeneous shape"), and it names neither the function nor the element. On numpy 1.22 there is first a deprecation warning, and then an error; both files pass there too.
- `ut3_stack(())` raises `IndexError` ("tuple index out of range"), where the frontend raises a `ValueError` that says what is missing.

### Lines

Not counting blank lines, imports and module docstrings.

| File | Helpers | Test classes |
|---|---|---|
| `test_stacks.py` | 31 (7 functions) | 91 |
| `test_backend_stacks.py` | 28 (7 functions) | 86 |

`at`, `trees` and `assert_same_masks` do the same in both files; `at` and `trees` are identical.

The faulty copies, and the scripts that plant, probe and run them, are in `/media/nick/Expansion/t3toolbox_work/scratch/b24_check` (`_tools/plant.py`, `probe.py`, `show.py`, `runall.sh`).
