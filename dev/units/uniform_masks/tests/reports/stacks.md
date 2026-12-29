# Stacks: `stack` and `unstack`

Tests: `tests/uniform/test_stacks.py` (10) and `tests/uniform/test_backend_stacks.py` (11). Together about 2 seconds.

**What is tested.** Element `c` of a stack is at `[:, c_1, ..., c_k]` of every array and at `tree[c_1]...[c_k]` of the nested tuple. `unstack` and `stack` are each held to this on their own, with no stack, the stacks `(3,)` and `(1, 2, 3)`, and one mode; `unstack` with the empty stack `(2, 0)` too. Arrays are compared at the real slots, masks slot by slot. That they are inverse to each other follows, so there is no test of a round trip. No bound or identity of my own stands in the tests.

## Findings

No function computes a wrong answer on an ordinary input. The findings are small.

**A. The backend's `ut3_stack` and `ut3_stack_masks` raise an unhelpful error when there is no element.** The frontend raises a `ValueError` that names the function.

```python
ut3_stack(())         # IndexError: tuple index out of range
ut3_stack(((), ()))   # the same
```

These are what `ut3_unstack` returns for the stacks `(0,)` and `(2, 0)`, so there `stack` does not undo `unstack`, in the frontend either. It cannot: the nested tuple `()` no longer says what the core shapes were, and `(0,)` and `(0, 2)` both give it. The docstrings say "inverse" without this exception. The frontend's refusal is tested; the backend's `IndexError` is not, since it does not look intended.

**B. The backend's `ut3_stack` does not check that the two arrays of an element fit each other**, and returns a pair that is not a T3. The other functions of the module check this with `match_types`; here the nested tuple has only a comment for a type.

```python
B, G = np.ones((3, 4, 7)), np.ones((3, 5, 4, 5))
ut3_stack(((B[:2], G), (B[:2], G)))   # shapes (2, 2, 4, 7) and (3, 2, 5, 4, 5): two modes and three
```

In the same way `ut3_stack_masks` takes masks that are not boolean. Elements whose widths differ from each other are refused, by numpy's own error about an inhomogeneous array, which names neither the function nor the width.

**C. What `stack` does with elements that already have a stack is not clear.** Not tested: a question for the maintainer.

```python
x = ut3.UT3Supercores(np.ones((3, 2, 4, 7)), np.ones((3, 2, 5, 4, 5)), (4, 5, 6))   # stack (2,)
y = ut3.UT3Supercores.stack((x, x, x))
y.stack_shape          # (3, 2): the new axis comes first
y.unstack()[0]         # a tuple of two, not x: unstack takes both axes apart
```

`UT3Masks.stack` and the backend's functions do the same. The error message of the frontend's `stack` knows the case ("one N, n, r and one stack"); its signature and docstring do not mention it; the backend's comments say "unstacked" pairs.

**D. The comments beside `tree` are incomplete.** `UT3Masks.stack` says "of one n and r"; one `d` and one stack are needed too. Both `stack` methods also take lists: the comment says "a nested tuple", the error of `_all_of` says "in a tuple or a list". Not tested, for the same reason as C.

## The older tests

Read after the tests were written. Left out:

- `test_unstack_and_stack` (arrays, masks): the same claim as here. Its stacking half is a round trip through `unstack`; here it is a definition. One mode is among the cases here too.
- `TestTheMasks.test_unstack`, that masking and unstacking commute: follows from the two definitions, and compares padding.
- `test_what_is_returned`, that the result is a tuple of two numpy arrays: the shapes of both arrays are compared here.
- `test_two_shapes_are_refused`: the refusal is here. Not taken over: that the message has both shapes in it, and the run under jit.
- `TestStacksAndIndices`: frames, base points and tangents, which are other families. Its two ideas that apply (one shape, no object of another class) are here.
- `TestMapOverStack`: has its own tests, left as they are.

## The fault script

None of these functions has a parameter with a default, so the script has almost nothing to plant.

| Function | unchanged | forget:masks | nudge | junk |
|---|---|---|---|---|
| `UT3Supercores.unstack` | green | - | green, ok | nothing to change |
| `UT3Supercores.stack` | green | - | green, ok | nothing to change |
| `UT3Masks.unstack` | green | - | nothing to change | nothing to change |
| `UT3Masks.stack` | green | - | nothing to change | nothing to change |
| `ut3_unstack` | green | - | green, ok | nothing to change |
| `ut3_stack` | green | - | green, ok | nothing to change |
| `tree_depth_of_tree_over_leaf` | green | - | nothing to change | nothing to change |
| `ut3_unstack_masks` | green | red, seen | nothing to change | nothing to change |
| `ut3_stack_masks` | green | - | nothing to change | nothing to change |

No line needs a test. "Nothing to change" under junk: the script fills the padding only where masks are returned beside the arrays, or finds no floating numbers. That the tests do not look at padding holds by how they compare, through `real_blocks`.

Also run: both files at four other sets of seeds, all green; the type-test mode of the guidance page, no findings.

## After the check

The check is `stacks_check.md`. The fault script was run again on all nine functions: the table above is unchanged. I also ran the revised tests on the 30 faulty copies of the check. Of the 11 faults that neither file saw, 9 are now seen. Not seen are f05 and f17, and f09, which the removed tests had caught.

Changed:

- The stack `(2, 3)` became `(1, 2, 3)`, which shows whatever two axes show (f07, f18, f19, f26; G1). A case with one mode (f20; G2). `unstack` with the stack `(2, 0)` (f22).
- The masks are drawn with a left leg of rank zero (f21; G3).
- The element that does not fit is the last of the last branch of a nested tuple (f03; C1), and its mode sizes are those of the others in another order (f04; G4).
- The backend's masks are compared as boolean arrays (f23; G6).
- The unstacking functions are given arrays with another number of modes or another `n`, and one bond mask too few, beside two stacks. The name of the function is no longer asked for (f24, f25; G7, B1).
- The refusals of another class and, in the backend, of uneven nesting are tests of their own (A1). In the frontend, uneven nesting and no element stay together: both say that the nested tuple is not one of a stack.
- `trees`, which paired leaves with places by their order, is gone. `nested` builds the nested tuple from a dict that says which element is at which place (E1).
- The two tests of elements with a stack are taken out (B2, f09): finding C.

Not taken:

- f05, G5, the refusal of a bundled `UniformTuckerTensorTrain`: that class is to be removed, and a test here would tie these files to its module. While both exist, the refusal is what keeps its masks from being lost without a word, and no test in these two files holds it.
- f17, G8, a list in place of a tuple: whether lists are meant is not clear, finding D.

## The guidance page and the reference module

- `random_t3` draws `N` as one of two values, so elements drawn one by one for a stack need `N=` given. Its docstring says that `N` is drawn; a word there that elements to be stacked need one `N` would help.
- `tests/uniform/test_cut_join_reverse.py` and its backend twin still have cases in single precision and compare dtypes, which the page now says not to do.
- `tree_depth_of_tree_over_leaf` is called internal in its module's docstring, and only `stack` functions use it. It has a small test because the brief lists it; `ut3_stack` would show a mistake in it too.
