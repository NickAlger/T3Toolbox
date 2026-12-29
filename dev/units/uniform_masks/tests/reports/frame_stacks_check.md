# A check of the tests of the stacks `C` and `K` at a frame

Files: `tests/uniform/test_frame_stacks.py` (34 tests), `tests/uniform/test_backend_frame_stacks.py` (35 tests). 40 faults were planted and 3 were not seen: `st_check_covector`, `st_single`, `cls_stack_class`. One more fault, thought of while reading the tests, was not seen either.

On the unchanged library both files pass, each with one expected failure, at the seeds in the files and at 8 others. Eight faults that depend on the draw were run again at 3 other seeds and were seen each time.

## 1. The faults

The list was written before the test files were opened. Each was first shown to change a result or a refusal on a valid input.

| | Fault | Where | Frontend file | Backend file |
|---|---|---|---|---|
| 1 | `ufv_unstack_axes`: ufv_unstack peels two axes of C in the wrong order | `ufv_unstack` | seen | seen |
| 2 | `ufv_stack_axes`: ufv_stack puts two tree levels in the wrong order | `ufv_stack` | seen | seen |
| 3 | `ufv_stack_appended`: frames that have a stack: the new axes go after it, not before | `ufv_stack` | seen | seen |
| 4 | `masks_stack_axes`: ufv_stack_masks puts two tree levels in the wrong order | `ufv_stack_masks` | seen | seen |
| 5 | `masks_stack_appended`: masks that have a stack: the new axes go after it, not before | `ufv_stack_masks` | seen | seen |
| 6 | `masks_unstack_right_first`: ufv_unstack_masks gives every element the right mask of the first | `ufv_unstack_masks` | seen | seen |
| 7 | `unstack_frame_leading`: utv_unstack_frame_stack peels the leading axes of K+C, not C | `utv_unstack_frame_stack` | seen | seen |
| 8 | `unstack_frame_coord_axes`: two axes of C: the coordinates are paired with the frame of the transposed place | `utv_unstack_frame_stack` | seen | seen |
| 9 | `stack_frame_leading`: utv_stack_frame_stack puts C before K | `utv_stack_frame_stack` | seen | seen |
| 10 | `stack_frame_no_match`: utv_stack_frame_stack does not check that the coordinates fit the frames | `utv_stack_frame_stack` | no | seen |
| 11 | `unstack_tangent_axes`: utv_unstack_tangent_stack peels two axes of K in the wrong order | `utv_unstack_tangent_stack` | seen | seen |
| 12 | `stack_tangent_axes`: utv_stack_tangent_stack puts two tree levels in the wrong order | `utv_stack_tangent_stack` | seen | seen |
| 13 | `sum_list_form`: utv_sum_tangent_stack no longer takes a list of axes | `utv_sum_tangent_stack` | seen | seen |
| 14 | `sum_tuple_negative`: a negative axis within a tuple is not counted from the end of K | `utv_sum_tangent_stack` | seen | seen |
| 15 | `sum_negative_from_C`: a negative axis is counted from the end of K+C, so it sums over C | `utv_sum_tangent_stack` | seen | seen |
| 16 | `sum_no_range`: an axis out of range wraps round instead of raising | `utv_sum_tangent_stack` | seen | seen |
| 17 | `sum_no_guard`: n_tangent larger than the stack is not refused, core axes are summed | `utv_sum_tangent_stack` | no | seen |
| 18 | `sum_none_empty`: axis=None with no stack K sums over C | `utv_sum_tangent_stack` | seen | seen |
| 19 | `sum_axis_zero`: axis=0 is taken for None, all of K is summed | `utv_sum_tangent_stack` | seen | seen |
| 20 | `sum_front_whole`: sum_tangents counts axis= within K+C: an axis of C may be summed | `sum_tangents` | seen | no; frontend only |
| 21 | `st_check_two`: stack_tangents compares only the second element's frame with the first's | `stack_tangents` | seen | no; frontend only |
| 22 | **`st_check_covector`**: stack_tangents does not compare the frames of covectors | `stack_tangents` | no | no; frontend only |
| 23 | `st_check_right`: stack_tangents does not compare the right cores of the frames | `stack_tangents` | seen | no; frontend only |
| 24 | `st_check_unsafe`: stack_tangents refuses different frames in unsafe mode too | `stack_tangents` | seen | no; frontend only |
| 25 | `st_after_K`: elements that have a stack K: the new axes go after it, not before | `stack_tangents` | seen | no; frontend only |
| 26 | **`st_single`**: a tuple of one vector comes back without its stack K = (1,) | `stack_tangents` | no | no; frontend only |
| 27 | `st_mixed`: a covector among vectors is not refused, and becomes a vector | `stack_tangents` | seen | no; frontend only |
| 28 | `unstack_tangents_class`: unstack_tangents of covectors gives vectors | `unstack_tangents` | seen | no; frontend only |
| 29 | `unstack_tangents_noK`: unstack_tangents without K gives a tuple of one | `unstack_tangents` | seen | no; frontend only |
| 30 | `masks_unstack_noC`: UT3FrameMasks.unstack without C gives a tuple of one | `UT3FrameMasks.unstack` | seen | no; frontend only |
| 31 | **`cls_stack_class`**: UT3TangentSupercores.stack takes covectors, and gives a vector | `_one_layout` | no | no; frontend only |
| 32 | `layout_no_shape`: stack does not refuse elements of another shape with the same N | `_one_layout` | seen | no; frontend only |
| 33 | `layout_first_two`: stack checks the shape of the first two elements only | `_one_layout` | seen | no; frontend only |
| 34 | `stack_padded_shape`: the stacked point or vector has the padded mode sizes as its shape | `_AtFrame.stack` | seen | no; frontend only |
| 35 | `lists`: a tree of lists is not taken | `stacking._is_branch` | seen | seen |
| 36 | `csum_and`: ufv_coordinates_sum_stack: the masks are intersected, not united | `ufv_coordinates_sum_stack` | no | seen |
| 37 | `csum_V_junk`: ufv_coordinates_sum_stack: V is not masked before the sum | `ufv_coordinates_sum_stack` | no | seen |
| 38 | `csum_negative`: ufv_coordinates_sum_stack: axis=-1 sums over the modes | `ufv_coordinates_sum_stack` | no | seen |
| 39 | `csum_no_range`: ufv_coordinates_sum_stack: an axis out of range wraps round | `ufv_coordinates_sum_stack` | no | seen |
| 40 | `csum_axis_zero`: ufv_coordinates_sum_stack: axis=0 is taken for None | `ufv_coordinates_sum_stack` | no | seen |

`cls_stack_class` was repaired after its first run. As first planted it also failed on a tree without elements, and only the tests of that empty tree turned red. With just the class check wrong, no test sees it.

### The faults that no test saw

Here `u` is a vector and `g` a covector at `(f, m)`, `h` a covector at another frame, and `v` has `K = (2, 3)`.

| Fault | Input | The faulty copy returns | Right |
|---|---|---|---|
| `st_check_covector` | `ut3.stack_tangents((g, h), m)` | covectors with `K = (2,)`, `h` now at the frame of `g` | `ValueError`: two frames |
| `st_single` | `ut3.stack_tangents((u,), m)` | `u` itself, `K = ()` | `K = (1,)` |
| `cls_stack_class` | `UT3TangentSupercores.stack((g, g))` | a `UT3TangentSupercores` with `C = (2,)` | `TypeError`: these are covectors |
| `x_sum_empty_axes`, planted after reading, not in the count: `axis=()` is taken for `None` | `v.sum_tangents(())` | `K = ()`, all summed | `K = (2, 3)`, nothing summed |

Why each was missed:

- `test_refuses_vectors_at_different_frames` draws vectors only.
- No tree in either file has a single leaf. The `1` in `C = (1, 2, 3)` is an outer level.
- `test_refuses_another_class` always puts an element of the right class first, so a tree wholly of another class is not tried.
- No test passes an empty tuple of axes.

Each needs one more case in a test that is there: covectors in the first, `K = (1,)` in the table of cases, `cls.stack((other, other))`, and `((), ())` in `AXES`.

### The expected failure

`test_elements_with_a_stack_of_frames`, in both files, marks a real mistake in the library. I met it on my own before opening the tests. Two vectors with `C = (2,)` each, stacked, give an object with the right shapes and the wrong tensors; three raise `ValueError`. With `n_tangent = V.ndim - D.ndim` of the first leaf in `utv_stack_frame_stack`, both tests pass (reported as unexpected successes) and all the others still pass. So the tests claim the right thing.

## 2. The reading

The letters are explained below the tables. "Tree" is the nested tuple.

### `test_frame_stacks.py`

| Test | Its claim | Marks |
|---|---|---|
| `FrameSupercoresUnstack.definition` | `f.unstack()[c] = f_c` | F |
| `FrameSupercoresStack.definition` | `stack(t)_c = t[c]` | F |
| `.lists_and_tuples` | the same for 2 x 3 trees of lists and tuples |  |
| `.elements_with_a_stack` | `stack((f_0, f_1, f_2))` has `C = (3, 2)`, and part `k` is `f_k` |  |
| `.refuses_elements_of_different_layouts` | one size or the stack of one element differs: `ValueError` |  |
| `.refuses_what_is_not_a_stack` | an uneven or empty tree: `ValueError` |  |
| `.refuses_another_class` | masks or a vector among frames: `TypeError` |  |
| `FrameMasksUnstack.definition` | `m.unstack()[c] = m_c`, exactly | F |
| `FrameMasksStack.definition` | `stack(t)_c = t[c]`, exactly | F |
| `.lists_and_tuples` | the same for 2 x 3 trees of lists and tuples |  |
| `.elements_with_a_stack` | the new axes come before `C` |  |
| `.refuses_elements_of_different_layouts` | one width, `d` or the stack differs: `ValueError` |  |
| `.refuses_what_is_not_a_stack` | an uneven or empty tree: `ValueError` |  |
| `.refuses_another_class` | a frame among masks: `TypeError` |  |
| `AtAFrameUnstack.definition` | `x.unstack()[c]` is `(f_c, V[:, :, c], H[:, :, c])`, with all of `K` | E, F |
| `AtAFrameStack.definition` | `stack(t)` at `c` is `t[c]`, with stack `K + C` | E, F |
| `.lists_and_tuples` | the same for 2 x 3 trees of lists and tuples |  |
| `.elements_with_a_stack_of_frames` | the new axes come after `K` and before `C` (expected failure) |  |
| `.refuses_elements_of_different_layouts` | one size or the stack of one element differs: `ValueError` |  |
| `.refuses_elements_of_different_stacks_of_vectors` | `K = (3,)` beside `(2,)`, or `C = (2,)` beside `K = (2,)`: `ValueError` |  |
| `.refuses_what_is_not_a_stack` | an uneven or empty tree: `ValueError` |  |
| `.refuses_another_class` | one element of another class: `TypeError` | G |
| `UnstackTangents.definition` | `v.unstack_tangents()[k] = (f, V[:, k], H[:, k])` |  |
| `StackTangents.definition` | `stack_tangents(t)_k = t[k]`, at the one frame | G |
| `.lists_and_tuples` | the same for 2 x 3 trees of lists and tuples |  |
| `.elements_with_a_stack` | the new axes come before `K` |  |
| `.one_frame_is_one_at_the_real_slots` | frames equal at the real slots are one frame; with `None`, equal everywhere | A |
| `.refuses_vectors_at_different_frames` | one core differs: `ValueError`; in unsafe mode the coordinates are stacked | A, B, G |
| `.refuses_elements_of_different_layouts` | a size, `C` or `K` differs, or the masks have another stack: `ValueError` | A, C |
| `.refuses_what_is_not_a_stack` | an uneven or empty tree: `TypeError` or `ValueError` |  |
| `.refuses_another_class` | classes mixed, or points: `TypeError` |  |
| `SumTangents.vectors` | the tensor of the sum over `axis` is the sum of the tensors; the frame stays | G |
| `.covectors` | the coordinates of the sum are the sums of the coordinates | D |
| `.refuses_what_is_not_an_axis_of_K` | an axis out of range or given twice: `ValueError` | B |

### `test_backend_frame_stacks.py`

| Test | Its claim | Marks |
|---|---|---|
| `UfvUnstack.definition` | `tree[c] = (D, U, L, R)_c` | F |
| `.refuses_arrays_that_do_not_fit` | one of the four arrays has another stack, `d` or width: `ValueError` |  |
| `UfvStack.definition` | `stack(t)_c = t[c]` | F |
| `.lists_and_tuples` | the same for 2 x 3 trees of lists and tuples |  |
| `.elements_with_a_stack` | the new axes come before `C` |  |
| `.refuses_elements_that_do_not_fit` | one element of another `d` or width: `ValueError` |  |
| `.refuses_uneven_nesting` | an uneven tree: `ValueError` |  |
| `UfvUnstackMasks.definition` | `tree[c] = m_c`, exactly | F |
| `.refuses_arrays_that_do_not_fit` | one mask of another stack or `d`: `ValueError` |  |
| `UfvStackMasks.definition` | `stack(t)_c = t[c]`, exactly | F |
| `.lists_and_tuples` | the same for 2 x 3 trees of lists and tuples |  |
| `.elements_with_a_stack` | the new axes come before `C` |  |
| `.refuses_elements_that_do_not_fit` | one element of another `d` or width: `ValueError` |  |
| `.refuses_uneven_nesting` | an uneven tree: `ValueError` |  |
| `UtvUnstackFrameStack.definition` | `tree[c] = (f_c, (V, H)[:, :, c])` |  |
| `.refuses_coordinates_of_another_frame` | a pair of another stack, `d` or width than the frame: `ValueError` |  |
| `UtvStackFrameStack.definition` | `stack(t)` at `c` is `t[c]`, with stack `K + C` |  |
| `.lists_and_tuples` | the same for 2 x 3 trees of lists and tuples |  |
| `.elements_with_a_stack_of_frames` | the new axes come after `K` and before `C` (expected failure) |  |
| `.refuses_elements_that_do_not_fit` | one element of another `d`, width or `K`: `ValueError` |  |
| `.refuses_coordinates_of_another_frame` | all pairs of another `d` or width than their frames: `ValueError` |  |
| `.refuses_uneven_nesting` | an uneven tree: `ValueError` |  |
| `UtvUnstackTangentStack.definition` | `tree[k] = (V[:, k], H[:, k])` |  |
| `.refuses_coordinates_of_another_frame` | a pair of another stack, `d` or width than the frame: `ValueError` |  |
| `UtvStackTangentStack.definition` | `stack(t)_k = t[k]`, with stack `K + C` |  |
| `.lists_and_tuples` | the same for 2 x 3 trees of lists and tuples |  |
| `.elements_with_a_stack` | the new axes come before `K` |  |
| `.refuses_elements_that_do_not_fit` | one pair of another `d`, width or stack: `ValueError` |  |
| `.refuses_uneven_nesting` | an uneven tree: `ValueError` |  |
| `UtvSumTangentStack.definition` | `sum(V)`, `sum(H)` over the axes of `K` named | G |
| `.refuses_what_is_not_an_axis_of_K` | an axis out of range or given twice, or an impossible `n_tangent`: `ValueError` | A |
| `.refuses_arrays_that_do_not_fit` | `V` and `H` of two stacks or two `d`: `ValueError` |  |
| `UfvCoordinatesSumStack.definition` | the sum of the real parts, with the union of the masks | E |
| `.refuses_what_is_not_an_axis_of_the_stack` | an axis out of range: `ValueError` |  |
| `.refuses_arrays_that_do_not_fit` | one mask of another stack or `d`, or a shape of another `d`: `ValueError` |  |

### The marks

**A. Several claims: 4 tests.**

- `StackTangents.one_frame_is_one_at_the_real_slots`: junk does not separate frames, and what `masks=None` means.
- `StackTangents.refuses_vectors_at_different_frames`: the refusal, and what unsafe mode computes. It reads well as one test.
- `StackTangents.refuses_elements_of_different_layouts`: the elements against each other, and the masks against the frame.
- `UtvSumTangentStack.refuses_what_is_not_an_axis_of_K`: a bad `axis`, and a bad `n_tangent`.

**B. A correct implementation could fail: 2.**

- `StackTangents.refuses_vectors_at_different_frames`, the case `left`. It has `d = 2` and changes mode 1, so the core changed is the last left core. That core stands in no network (docstring of `UT3FrameSupercores`), and the two frames are the same map. A library that compared only the cores in use would fail here; I ran one, and `left` is the one case that turns red. The library does define equal frames as equal cores, so this is arguable. With three modes and mode 1 changed, all four cores are in use and the question goes away.
- `SumTangents.refuses_what_is_not_an_axis_of_K`, the axes `(0, 0)` and `(0, -2)`. The test wants the word `axis` in the message, and the message is numpy's, `duplicate value in 'axis'`. The library has no check of its own there.

**C. An input that cannot show what the test says: 1.** `StackTangents.refuses_elements_of_different_layouts` says "in every mode" and runs in unsafe mode only. I ran the frame sizes and the stack `C` in safe mode, and they are refused there too.

**D. An identity the test argues for: 1, and it holds.** `SumTangents.covectors`: the dot of a covector with a vector is linear in the covector, and the dots with all vectors determine its real coordinates. So the coordinates of the sum are the sums.

**E. Helpers I had to study: 2.**

- Frontend, `assert_same` with `draw` and `element`. Each handles frames, points and vectors by branches, `assert_same` calls itself for the frame, and `draw` drops `K` without a word for a point.
- Backend, `draw`. The method `self.draw` of `TestUfvCoordinatesSumStack` has the name of the module's function and returns other things.

**F. A claim made twice: 1, in 10 tests.** The first two `CASES` differ only in `K`. For frames and masks, which have no `K`, they are one case: the eight definitions of `UT3FrameSupercores`, `UT3FrameMasks` and the `ufv_` functions. The same goes for points in the two `AtAFrame` definitions. It costs almost nothing.

**G. Claims I expected and did not find: 4.** They are the four faults not seen: covectors at two frames, a tree of one element, a tree wholly of another class, and `axis=()`.

Nothing else was found. No test reads padding, bits or the ragged layer. Comparing slot by slot, and not by the tensor, is right here: the masks are stacked by another method, so a slot has to keep its place. The left leg of rank 0 that the helpers promise does occur in the definitions at these seeds (`SumTangents.vectors` asks for wider legs), and in the sums the masks of the elements do differ.

### Lines

Without blank lines and comment lines, docstrings counted:

| File | Helpers and tables | Test classes |
|---|---|---|
| `test_frame_stacks.py` | 71 | 320 |
| `test_backend_frame_stacks.py` | 71 (9 of them in methods) | 309 |

`at`, `nested`, `trees_of_two_by_three` and `CASES` stand in both files.
