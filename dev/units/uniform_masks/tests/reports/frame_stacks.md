# The stacks `C` and `K` at a frame: `stack`, `unstack`, `stack_tangents`, `unstack_tangents`, `sum_tangents`

Tests: `tests/uniform/test_frame_stacks.py` (35) and `tests/uniform/test_backend_frame_stacks.py` (36). Together about 4 seconds. Two are expected failures, both for finding A.

**What is tested.** Element `c` of the stack `C` is at place `c` of the axes `C` of every array, and vector `k` at place `k` of the axes `K` of the coordinates. `stack` and `unstack` are each held to that on their own, with stacks of no, one, two and three axes, both stacks at once, `K = C = (2,)`, and one mode. Arrays are compared at the real slots, masks slot by slot. The sum of vectors is compared as a tensor, that of covectors in its coordinates. No bound or identity of my own stands in the tests.

## Findings

### A. `stack` of points, vectors or covectors that already have a stack `C` of frames puts them in the wrong places

With as many elements as `C` is long, the answer is wrong and nothing is said. Otherwise it raises.

```python
import numpy as np, t3toolbox.uniform as ut3
np.random.seed(0)
def draw():                                                       # a vector at each of two frames
    p, m = ut3.MANIFOLD.base_point(*ut3.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2,)))
    return ut3.MANIFOLD.randn(p.frame, m), m
(u, mu), (v, mv) = draw(), draw()
y, m = ut3.UT3TangentSupercores.stack((u, v)), ut3.UT3FrameMasks.stack((mu, mv))
# norms of the tensors, u above v:   [[5.124, 4.232], [6.243, 4.855]]
# norms of the tensors of y:         [[5.124, 5.029], [4.257, 4.855]]
```

The frames get the new axes before `C`, and the coordinates after it, so element `(0, 1)` of `y` is frame 1 of `u` with the coordinates of `v` at its frame 0. With three elements the two arrays no longer fit, and the error is that of `match_types` ("disagree on C").

The cause is in `utv_stack_frame_stack`, `backend/algebra/utv_operations.py`: `n_tangent = get_first_leaf(coordinates_tree).ndim - 3` counts all stack axes of the first `V` as `K`. Subtracting the number of axes of the first `D` counts `K` alone:

```python
n_tangent = stacking.get_first_leaf(coordinates_tree).ndim - stacking.get_first_leaf(paired_tree).ndim
```

Tried on a copy: both expected failures then pass, and the other tests stay green. The library is unchanged.

**The ragged layer has the same mistake.** `T3Tangent.stack_frame((a, b))`, with a stack `(2,)` in each, gives norms `[[4.397, 5.929], [4.387, 3.988]]` where those of `a` and `b` are `[[4.397, 4.735], [5.108, 3.988]]`. The same line is in `backend/algebra/tv_operations.py`. No test in these files holds the ragged one.

### B. The backend's stacking functions do not check that the arrays of an element fit each other

`ufv_stack`, `ufv_stack_masks` and `utv_stack_tangent_stack`, as `ut3_stack` in row 56 of the findings. `utv_stack_frame_stack` does check. Not tested.

```python
ufv_stack([(D[:2], U, L, R)] * 2)              # D of two modes beside three: returns arrays of 2, 3, 3, 3 modes
utv_stack_tangent_stack([(V[:2], H)] * 2)      # the same
ufv_stack_masks([masks_of_integers] * 2)       # returns integers, where the signature says bool
```

Elements that do not fit one another are refused by numpy's error, which names no function.

### C. Small things in `sum_tangents` and the two sums of the backend

- `axis: Union[None, int, Sequence[int]]`, but only a list or a tuple is taken as a sequence: `v.sum_tangents(range(2))` raises `TypeError: '<=' not supported between instances of 'int' and 'range'`.
- The errors for a bad axis name `sum_tangents` and `sum_stack`, also when `utv_sum_tangent_stack` or `ufv_coordinates_sum_stack` was called.
- `ufv_coordinates_sum_stack` takes one axis or all; `utv_sum_tangent_stack` takes several. Each does what its signature says.

### D. `stack_tangents` of no element

`stack_tangents((), masks)` raises `TypeError` ("got a tuple in it"), where the `stack` methods raise `ValueError` ("needs at least one"). The test takes either.

### E. Docstrings and comments

- The module docstring of `utv_operations.py` describes the old classes: `UT3Tangent`, `.data` with the masks in it, `unstack_frame`, `stack_frame`.
- The comments beside `tree` say "a nested tuple", as in row 57; that of `UT3FrameMasks.stack` leaves out one `d` and one stack. The backend's say the elements are unstacked.
- `utv_unstack_tangent_stack` states `real=` for the coordinates though it takes no masks; `utv_unstack_frame_stack` beside it does not.

## The older tests

Read after mine were written. What they check and mine do not:

- Round trips, `stack(unstack(x))`, to the bit: follows from the two definitions, which are tested, and it cannot see a mistake made in both. Bits and padding are not compared.
- That the leaves of `unstack_tangents` hold the very object `v.frame` (`assertIs`): how it is done today. That the frame is the same is tested.
- `test_stack_frame_jax_supercores_host_masks`: jax, for the shared table.
- `test_varying_C_corewise_norm_per_element_vs_ragged`, `test_K_stack_equivalence_vs_ragged`, the dimension of the tangent space: other functions, or the ragged layer.
- `TestTangentAtFrameStacks`: the constructor, in `test_frame_objects.py`, and masking.

Stacks of elements that differ in rank, the refusals and the masks of `ufv_coordinates_sum_stack` that differ over the stack are all in the new tests. None of the older tests stacks elements that have a stack `C`, which is why finding A was not seen.

## The fault script

`ok` and `nothing to change` are the script's words. No line needs a test.

| Function | unchanged | faults planted | nudge | junk |
|---|---|---|---|---|
| `UT3FrameSupercores.unstack`, `.stack` | green | none to plant | green, ok | nothing to change |
| `_AtFrame.unstack`, `.stack` (points, vectors, covectors) | green | none to plant | green, ok | nothing to change |
| `_Coordinates.sum_tangents` | green | `ignore:axis` red, seen | green, ok | nothing to change |
| `_Coordinates.unstack_tangents` | green | none to plant | green, ok | nothing to change |
| `stack_tangents` | green | `forget:masks` red, seen | green, ok | nothing to change |
| `UT3FrameMasks.unstack`, `.stack` | green | none to plant | nothing to change | nothing to change |
| `ufv_unstack`, `ufv_stack` | green | none to plant | green, ok | nothing to change |
| `ufv_coordinates_sum_stack` | green | `forget:masks`, `ignore:axis` red, seen | green, ok | nothing to change |
| `utv_unstack_tangent_stack`, `utv_stack_tangent_stack` | green | none to plant | green, ok | nothing to change |
| `utv_unstack_frame_stack`, `utv_stack_frame_stack` | green | none to plant | green, ok | nothing to change |
| `utv_sum_tangent_stack` | green | `ignore:axis` red, seen | green, ok | nothing to change |
| `ufv_unstack_masks` | green | `forget:frame_masks` red, seen | nothing to change | nothing to change |
| `ufv_stack_masks` | green | none to plant | nothing to change | nothing to change |

"Nothing to change" under junk: the script knows the padding of a T3 beside its masks, and not that of a frame. That these tests do not look at padding holds by how they compare, at the real slots only.

Since the script had so little to plant, I planted 22 faults by hand in a copy: a check dropped, `K` and `C` exchanged, a negative axis off by one, the masks intersected instead of joined, and the like. Each turned red in the file of the function it is in.

Also run: both files at six other sets of seeds, green; the type-test mode of the guidance page, 0 findings.

## The guidance page and the reference module

- The reference module compares T3s and frames through lists of blocks. For a whole stack, `frame_real_slots` and `coordinate_real_slots` with `A[real]` were simpler. A comparison "same frame at the real slots", which both files here write for themselves, may be worth having there if other families need it.
- `at`, `nested`, the uneven trees and `assert_nested_like` are now in four files, `test_stacks.py` and its backend twin among them.

## After the check

The check is `frame_stacks_check.md`. The fault script was run again on all the functions: the table above is unchanged. My 22 faults are seen as before, and so are now the four that the check found unseen. With the one-line change of finding A both expected failures still pass. Six other sets of seeds are green, and the type-test mode has 0 findings.

Changed:

| Fault or mark | Change |
|---|---|
| `st_check_covector` | the test of different frames runs over vectors and covectors |
| `st_single` | the case `K = C = (1,)`, a tree of one element, for every function with the table of cases |
| `cls_stack_class` | each wrong class is tried beside an element of the right class, and in every place |
| `axis=()` | sums over no axis, in both files |
| A | the masks that do not fit the frame, and the bad `n_tangent`, have tests of their own |
| B, the last left core | the frame has three modes and the middle one is changed, so each of the four cores stands in a network |
| B, an axis given twice | the word `axis` is no longer asked of the message |
| C | the different layouts are refused in safe and in unsafe mode, and both are run |
| E | frontend: frames have their own `draw_frame`, `frame_element` and `assert_same_frame`, so `draw`, `element` and `assert_same` no longer branch on them, and nothing calls itself. Backend: the method is `draw_summands` |
| F | the case with `K` and no `C` has one mode, so for frames, masks and points it is no longer the first case again |

Not taken:

- A, `refuses_vectors_at_different_frames`: the refusal and what unsafe mode computes stay together, on one input. The check finds that it reads well.
- A, `one_frame_is_one_at_the_real_slots`: it says what the masks do here, and that takes the same two frames with them and without.
- D: the identity holds, and its reason is in the docstring of the test. Nothing to change.
- Faults 10, 17 and 36 to 40 are not seen by the frontend file. They are in functions, or checks, of the backend that the frontend does not call or cannot reach, and the backend file sees them.
- E, a point given no `K`: `draw_at` still leaves it out, so that points can share the table of cases. Its docstring says so.
