# A point at larger ranks: `augmented_base_point`, `base_point_at_augmented_frame`

Tests: `tests/uniform/test_augmented_point.py` (17, one an expected failure) and `tests/uniform/test_backend_augmented_point.py` (17), about 5 s together, 2 s of it one test
(200 random frames). They also passed at eight other sets of seeds. In the mode that checks signatures, everything they show is already on the committed list. No function gave a
wrong tensor or a frame that is not orthonormal.

## Findings about the library

**1. Ranks at least those of `x` can be refused when `x` is not of minimal ranks.** `docs/aligned_augmented_frame.md` says of the old point "whose ranks need not be minimal; the
target's must be at least those". `augmented_base_point` first lowers the ranks asked for to minimal ones, and these can be below the ranks of the frame of `x`. The frame keeps slack
that only the right side of the network shows: here `left[2] = 5`, beside a last mode of Tucker rank 3.

```python
x, m = random_t3(np.random.default_rng(0), r=6, tucker_ranks=3, tt_ranks=np.array([1, 3, 5, 1]))
ut3.augmented_base_point(x, m, (4, 4, 4), (1, 4, 6, 1))    # RuntimeWarning: using (1, 4, 4, 1); then
# ValueError: the target left stores are below the old frame's: the target ranks must contain the old structure
```

The same happens with the ranks of `x` themselves, and with a Tucker rank above the product of its bonds. With `(4, 4, 5), (1, 4, 5, 1)` it works. No frame of the lowered ranks holds this
frame of `x`, so a repair would take the point of `x` at minimal ranks first, or say that this is a limitation. That is a decision; the test is kept as an expected failure
(`test_ranks_of_x_not_minimal_from_the_right`).

**2. A boundary leg of rank 0 passes the check `squashed`, and the refusal then speaks of something else.** The signature says "rank 0: the zero tensor", which holds of inner edges. With
`tt_ranks = (0, 2, 2, 1)` the error is that of `ufv_augmented_centers`, about legs that do not fit. Not tested.

**3. Two limitations are not in the signature or the docstring of `augmented_base_point`:** a stack that mixes zero tensors (a rank 0) with others is refused, and so are boundary ranks other than
1 among those asked for. Both are tested as limitations.

**4. Errors that do not name their function, and an old doctest.** Several errors of `ufv_augmented_frame` name no function: finding 1 is one, a block too small is another. Through
`augmented_base_point` the reader does not learn which call failed. The doctest of `ufv_augmented_centers` uses the old `UniformTuckerTensorTrain`, which is to be removed.

**5. Elements of a stack share their random stream.** The seeds depend on the store, the mode and the old rank, and not on the element, so the new directions of two elements are not independent draws.
Each is Haar-distributed, which is all that is promised. A line in the docstring would do.

## Results that stand only in the tests

- **Uniform new directions.** If `q` is uniform on the unit sphere of the complement of `Q`, of dimension `p`, then `E q = 0` and `E q q^T = (I - Q^T Q) / p` (rows of `Q` orthonormal), by
  symmetry. An entry of `q` has variance at most `1 / p`, and one of `q q^T` at most `3 / (p (p + 2)) <= 1 / p`. The test allows five standard deviations of the mean. It checks these two moments,
  for each of two new directions, in mode 1 of each kind of core, and not the whole distribution.
- **Shared modes.** Under sharing `aba`, the ranks `(4, 4, 4), (1, 2, 2, 1)` on shape `(4, 5, 4)` are minimal: the shared factor needs the rank of two matricizations side by side, `2 + 2`. The up ranks are then `(2, 4, 2)`.
- **The slots before `split`** of the result are a point of `x` by themselves: an orthonormal frame of the ranks of `x` whose `2d` centers each give the tensor.

## What the older tests check and these do not

| Older test | Why not |
|---|---|
| the frame equals the ragged one, or the old class's, to 1e-12; the empty frame equals the scattered ragged one | the other layer; a gauge |
| real entries equal bit by bit with zeros and with junk in the padding; tied factors equal bit by bit | bits. Every input here has junk, and the expected values do not depend on it |
| the arrays of the empty frame are of dtype `float` | precision |
| an old frame that is itself in block layout | the random masks have gaps in every edge, which includes that layout |
| `oversampled_ranks`, `fitting.augmented_start`, `local_model`, the alignment step and loop, `ufv_compact_frame` (most of `test_augmented_start.py` and of `TestAugmentedFrameWidths`) | other families |

Added after reading them: that the new real slots stand first in their block, which the signature states.

## The fault script

Every planted fault is seen, and no allowed change turns a test red. "junk" has nothing to change, since it fills the padding of T3s and these functions return frames.

```
target: t3toolbox.uniform.augmented_frames.augmented_base_point
tests:  tests/uniform/test_augmented_point.py
  unchanged                            green    3.5 s
  forget:masks                         red     11.9 s   wanted red    seen
  ignore:sharing                       red      2.8 s   wanted red    seen
  ignore:seed                          red      2.7 s   wanted red    seen
  ignore:tucker_block                  red      3.1 s   wanted red    seen
  ignore:tt_block                      red      3.6 s   wanted red    seen
  nudge                                green    3.5 s   wanted green  ok
  junk                                 green    2.9 s   wanted green  nothing to change
target: t3toolbox.uniform.augmented_frames.base_point_at_augmented_frame
tests:  tests/uniform/test_augmented_point.py
  unchanged                            green    3.2 s
  forget:p_masks                       red      4.5 s   wanted red    seen
  forget:masks                         red      4.1 s   wanted red    seen
  nudge                                green    3.2 s   wanted green  ok
  junk                                 green    3.3 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.uniform_augmented_frames.ufv_empty_frame
tests:  tests/uniform/test_backend_augmented_point.py
  unchanged                            green    4.0 s
  ignore:N                             red      3.8 s   wanted red    seen
  ignore:stack_shape                   red      4.4 s   wanted red    seen
  ignore:use_jax                       red      3.7 s   wanted red    seen
  force:use_jax=True                   red     20.2 s   wanted red    seen
  ignore:legs                          red      3.9 s   wanted red    seen
  nudge                                green    4.0 s   wanted green  ok
  junk                                 green    4.1 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augmented_frame
tests:  tests/uniform/test_backend_augmented_point.py
  unchanged                            green    4.3 s
  forget:old_frame_masks               red      9.4 s   wanted red    seen
  ignore:sharing                       red      4.3 s   wanted red    seen
  ignore:seed                          red      4.2 s   wanted red    seen
  ignore:tucker_block                  red      4.6 s   wanted red    seen
  ignore:tt_block                      red      4.1 s   wanted red    seen
  nudge                                green    4.0 s   wanted green  ok
  junk                                 green    3.9 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augmented_centers
tests:  tests/uniform/test_backend_augmented_point.py
  unchanged                            green    4.0 s
  forget:old_masks                     red      5.6 s   wanted red    seen
  forget:frame_masks                   red      7.8 s   wanted red    seen
  nudge                                green    3.6 s   wanted green  ok
  junk                                 green    4.1 s   wanted green  nothing to change
```

## The guidance page and the reference module

Nothing was in the way. `random_frame(masks=...)` with `random_masks` said everything needed. Three small helpers are in the test files: `assert_point`, in a third copy (the others are in the two
`base_point` files), `padded`, and a frame whose edges have the ranks of another one or one more. `assert_point` could move to the reference module.

## After the check

The tables above are of the revised tests. The six faults that no test saw, and `e_legs_swapped` on the backend file, are now seen: I ran the revised files against the reader's copies of the library.

| Item | What was done |
|---|---|
| `a_zero_N` | `test_widths` compares `p.frame.N` too |
| `a_mixed_forms` | a row in `augmentations`: Tucker ranks for all elements, TT ranks for each |
| `f_block_up`, `f_block_right`; `test_refuses` with several claims | split in two. `test_refuses_a_block_too_small` has a row for each kind of edge, where that kind alone gains more than the block has; `test_refuses_ranks` has the others, each row labelled by its rule |
| `late_zero_sharing` | `test_sharing` also starts from the zero tensor |
| `late_haar_second` | two new directions on each edge, and each is tested. It costs nothing |
| `test_from_the_zero_tensor` reads the legs from the function | compared with the legs given |
| the backend's `test_definition` with several claims | split into `test_masks` and `test_cores` |
| `test_same_tensor` | removed. It relied on two functions choosing one basis, and what is left of its claim follows from `test_definition`: the centers are the old ones, padded with zeros |
| `assert_point`, the reshape | a `tensordot` over the other axes |
| the branch `narrower` | gone: each case says how many slots of padding its old frame has at the end of every edge |

Not taken:

- **`test_limitations` in three tests.** The rows are named, and a red one says which limitation.
- **`larger_frame` and the backend's `old_and_new` as one helper.** They would have to go to the reference module; each file reads by itself as it is.
- **Traced masks are refused.** That needs jax, which is not used in these files: a row for the table in `tests/test_dispatch.py`.
