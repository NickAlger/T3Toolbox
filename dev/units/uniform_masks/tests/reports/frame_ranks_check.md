# Check of the tests of the ranks of a frame and the dimension

Of `tests/uniform/test_frame_ranks.py`, for `frame_minimal_ranks`, `frame_has_minimal_ranks` and `tangent_space_dimension`. The family has one test file, the
frontend one, so the tables have no column for a backend file.

**In short.** 27 faults were planted before the tests were read: 26 seen, 1 not seen (`a07`). Two of the 26 are seen only because a refusal test stops
raising; no number shows them. That led to 4 more faults, planted after reading: none is seen. The largest gap is a rank above the size of its mode. The file
passes on the good copy at its own seeds and at 20 others (5 s a run).

## 1. The faults

`tv` is `t3toolbox/uniform/tangent_vectors.py`, `ranks` and `sharing` are in `t3toolbox/backend/algebra/`. "Minimal", "Has" and "Dimension" are the test classes of
the three functions.

| | What | Where | Seen by the frontend file |
|---|---|---|---|
| a01 | the right ranks at every bond | `tv._tensor_tt_ranks` | yes: Minimal. Dimension does not see it at the file's seed (mark C) |
| a02 | the left ranks at every bond | `tv._tensor_tt_ranks` | yes: Minimal, Dimension |
| a03 | up ranks for down ranks | `tv.frame_minimal_ranks` | yes: `test_sharing` only |
| a04 | up ranks for down ranks | `tv.tangent_space_dimension` | yes: `test_sharing` only |
| a05 | the padded `N` for the mode sizes | `tv.frame_minimal_ranks` | **only by a refusal**: labels that tie modes of two sizes no longer raise |
| a06 | the padded `N` for the mode sizes | `tv.frame_has_minimal_ranks` | **only by a refusal**, the same one |
| a07 | `masks=None`: the widths `rL` and `rR` swapped | `tv._given` | **no** |
| b01 | up ranks not looked at | `ranks.frame_has_minimal_ranks` | yes: `test_one_rank_that_is_off` |
| b02 | up must equal down | same | yes: `test_definition`, with sharing |
| b03 | the first right rank not looked at | same | yes: `test_one_rank_that_is_off` |
| b04 | the last left rank not looked at | same | yes: `test_one_rank_that_is_off` |
| b05 | at the legs, left must plainly equal right | same | yes: `test_definition` |
| b06 | left not compared with right inside | same | yes: `test_one_rank_that_is_off` |
| b07 | left against right decided for the whole stack at once | same | yes: Has, two tests |
| b08 | unequal ranks in a group pass | `ranks.has_minimal_ranks` | yes: `test_unequal_ranks_in_a_group` |
| c01 | `sharing` lost where there is a stack | `ranks.compute_manifold_dim` | yes: `test_sharing`, a refusal |
| c02 | a stack of two axes comes back in the wrong order | same | yes: Dimension |
| c03 | the right leg not counted | same | yes: Dimension |
| c04 | the last core treated as an inner one when there is one mode | same | yes: the case "one mode" |
| c05 | the factor term from the ranks before their reduction | same | yes: Dimension |
| d01 | bond 1 not bounded from the right | `ranks.compute_minimal_ranks` | yes: Minimal, Dimension |
| d02 | the left leg reduced | same | yes: Minimal, Has |
| d03 | the right leg reduced, with sharing only | same | yes: all three |
| d04 | in a group of three, two are counted | same | yes: Minimal, Has |
| d05 | only adjacent modes of one label are grouped | `sharing._groups_from_labels` | yes: all three |
| d06 | unequal ranks in a group looked for in the first stack element only | `ranks.compute_minimal_ranks` | yes: a refusal |
| d07 | a Tucker rank 0 raised to 1 | same | yes: the cases of rank 0 |
| | **planted after reading the tests** | | |
| e01 | Tucker ranks not limited by the mode sizes | `ranks.compute_minimal_ranks`, no sharing | **no** |
| e02 | `masks=None` on a stack: the stack is lost | `tv._given` | **no** |
| e03 | up ranks not looked at when there is one mode | `ranks.frame_has_minimal_ranks` | **no** |
| e04 | a rank 0 is never minimal | same | **no** |

### What shows the faults that are not seen

Run with `tests/` on the path. The comments give what the faulty copy returns and what is right.

```python
import numpy as np, t3toolbox.uniform as ut3
from _uniform_reference import random_frame
rng = np.random.default_rng(0)
def frame_of(shape, *ranks):                     # ranks D, U, L, R; real slots first, one slot of padding
    return random_frame(rng, shape, masks=ut3.UT3FrameMasks(*(np.arange(max(k) + 1) < np.array(k)[:, None] for k in ranks)))
def full(d, C, nD, nU, rL, rR):
    return ut3.UT3FrameMasks(*(np.ones((k,) + C + (w,), dtype=bool) for k, w in ((d, nD), (d, nU), (d + 1, rL), (d + 1, rR))))

# a07
frame, _ = random_frame(rng, (4, 5, 6), masks=full(3, (), 3, 3, 3, 5))
ut3.frame_minimal_ranks(frame, None)             # (3 3 3), (5 5 5 3)    right: (3 3 3), (3 3 3 5)
ut3.tangent_space_dimension(frame, None)         # 163                   right: 99

# e01 (and a05, a06 for the first two): Tucker rank 3 on a mode of size 2
frame, masks = frame_of((2, 5, 6), (3, 3, 2), (3, 3, 2), (3, 3, 2, 2), (3, 3, 2, 2))
ut3.frame_minimal_ranks(frame, masks)            # (3 3 2), (3 3 2 2)    right: (2 3 2), (3 3 2 2), the ranks of the dense tensor
ut3.frame_has_minimal_ranks(frame, masks)        # True                  right: False
ut3.tangent_space_dimension(frame, masks)        # 51                    right: 45, the dense span of the tangent vectors

# e02
frame, _ = random_frame(rng, (5, 6), masks=full(2, (3,), 2, 2, 2, 2))
ut3.frame_minimal_ranks(frame, None)             # shapes (2,), (3,)     right: (2, 3), (3, 3)

# e03: up rank 2 where the legs, of size 1, can fill 1
ut3.frame_has_minimal_ranks(*frame_of((6,), (1,), (2,), (1, 1), (1, 1)))                                        # True     right: False

# e04: the frame at a T3 of the ranks that the zero tensor needs, with legs of size 2
ut3.frame_has_minimal_ranks(*frame_of((4, 5, 6), (0, 0, 0), (0, 0, 0), (2, 0, 0, 0), (0, 0, 0, 2)))             # False    right: True
```

## 2. The reading

`T` is the tensor of a T3 with random cores at the ranks of the frame, its legs open. Letters refer to the marks below.

| Test | Its claim in one line | Marks |
|---|---|---|
| **Minimal** `test_definition` | the ranks returned are `rank(T)` at each Tucker edge and each inner bond, and the sizes of the legs | A, F, H |
| `test_sharing` | the same, where the rank of a group is that of `[T_(i1) ... T_(ik)]` for tied factors | A, F, H, I |
| `test_every_slot_real` | with `masks=None`, `D = 4`, `r = 1`, the ranks are all 1 | B |
| **Has** `test_definition` | true exactly where `(D, U, L, R)` are the ranks of the orthonormal frame at a T3 of the ranks `T` needs | A, F, G, H, I |
| `test_one_rank_that_is_off` | a frame with `D = U`, `L = R` minimal is minimal, and is not after a change of one of its 14 ranks by one | |
| `test_every_slot_real` | with `masks=None`, the widths `2, 2, 2` are minimal on a 5 x 6 matrix and `4, 1, 1` are not | B |
| `test_unequal_ranks_in_a_group` | ranks `(3, 3, 2)`, minimal alone, are not minimal with modes 0 and 2 tied | |
| **Dimension** `test_definition` | the dimension is that of the span of the dense tangent vectors at the frame | A, C, F |
| `test_sharing` | the same for tied tangent vectors, at the T3; and it is less than without sharing | C, D, H |
| `test_every_slot_real` | with `masks=None` and `r = 1`, it is `5 + 6 - 1` | B |
| `test_left_and_right_ranks_of_no_t3` (expected failure) | the span claim, at an orthonormal frame with `L = (1, 2, 1)` and `R = (1, 1, 1)` | E |
| **Refusals** `test_masks_of_another_width` | each of the four masks, one slot too wide, raises in both modes | |
| `test_labels_that_do_not_fit` | one label too few, and one label for modes of sizes 5 and 6, raise in both modes | |
| `test_unequal_ranks_in_a_group` | down ranks that differ in a group, in the second element, raise in both modes | |

### An input that cannot show the mistake (3)

- **A. No Tucker rank is above its mode size.** `many_ranks` draws `n` up to 6 on modes of size 5, and `small_ranks` up to 4 on modes of size 3, which looks like
  this case. But `frame_ranks` starts with `D = min(n, N)`, so no frame of any test has it, at any seed. The mode sizes are then never what lowers a rank.
  None of the three functions asks for an orthonormal frame, so `D_i` with more rows than columns is an ordinary input. Faults a05, a06, e01.
- **B. `full_masks` takes one `r` for `rL` and `rR`**, and has no stack. So `masks=None` is tested only where the two widths are equal. Faults a07, e02.
- **C. In the dimension tests, a left leg wider than the network can fill is left to luck.** At the file's seed no element of the stack has one. The case "a bond of
  rank 0" does, but the dimension is 0 there whatever the leg is. With a01, Dimension stays green at the file's seed, and `test_definition` fails at 5 of 12 other
  seeds. The test does not assert that the case is there. It takes one named case: shape `(4, 5, 6)`, `n = (2, 3, 2)`, `r = (5, 2, 2, 1)`, dimension 46, which the dense
  span confirms. (`TestFrameMinimalRanks` has 8 such elements of 60, and `TestFrameHasMinimalRanks.test_definition` asserts that it has some.)

### Several claims (1)

- **D.** `test_sharing` of the dimension also claims "smaller than without sharing". That line compares the function with itself. As a check that the input can
  fail it is useful, and could be said to be that.

### A claim that a correct implementation could fail (1)

- **E.** The docstring calls the result "the dimension of the tangent space at the frame" and "that of the manifold of Tucker tensor trains of the frame's shape and
  ranks". At a frame that is not that of a T3 the two differ, and the test takes the first. A function that is right by the second fails it for good. The
  writer's report raises this. Two things to add. The left and right ranks are not the only cause: the up ranks are not read either. With `L = R = (1, 2, 2, 1)`,
  `D = (2, 3, 2)`, `U = (2, 1, 2)` on `(4, 5, 6)` the function returns 30 and the tangent vectors span 26. The test's docstring names only the left and right chain.
  And the count in the writer's report gives the span here as well (26), and at `U = (1, 3, 2)`, `R = (1, 1, 2, 1)` (28, where the function returns 30).

### Arguments that the tests make for themselves (3)

- **F. Random cores.** *The ranks:* holds. A smaller rank is a polynomial condition on the cores, so random cores have the largest rank with probability one. The docs
  page that is cited states the result and does not prove it. *The dimension, tied:* holds, since those tensors are the derivative of the map at the T3. *The dimension
  in `test_definition`:* the result holds, but not by the argument in the header. There `D, U, L, R` are drawn independently, so the tensors are not the derivative of
  that map at any T3. The argument that does hold (make the frame orthonormal, then count gauged coordinates) is in the writer's report and not in the file.
- **G. `frame_ranks`** is the recurrence of the backend's `compute_orthogonal_representation_ranks`, written again, and part of the expected value of
  `TestFrameHasMinimalRanks.test_definition`. "No more orthonormal columns than rows" explains it but for one step: the right ranks are bounded by the left ones
  because the right sweep starts from the result of the left one. It is right: the masks of `orthogonal_representations` had these ranks for 150 of 150 random T3s.
- The two counts by singular values need a gap at `1e-10`. At 20 other seeds none was misjudged.

### Helpers I had to study (3)

- **H.** `needed_ranks` with `t3_at`: the last core `H` comes from drawing a whole random point and taking the last block of its centers, which hides that it is one array of
  normal numbers of shape `(rL, nD, rR)`. `test_sharing` of the dimension uses `t3_at` too.
- **I.** `many_ranks`: its first element is set by hand, and why it is there takes the docstring, the numbers and the backend's sweep to follow. It earns its place in
  `test_sharing` of the minimal ranks, where its value, 4, is asserted.
- `frame_ranks`, as in G.

### A claim made twice (0)

None. The three functions' tests of `masks=None`, and the two tests of unequal ranks in a group, are of different functions.

### Claims I expected and did not find (5)

1. A Tucker rank above the mode size, for all three functions (A).
2. `masks=None` with four different widths, and on a stack (B).
3. `frame_has_minimal_ranks` with one mode. The other two functions have that case. Fault e03.
4. `frame_has_minimal_ranks` with a rank 0. The other two have that as well. Fault e04.
5. `sharing` without a stack, for any of the three, beyond the refusal of labels that do not fit. It is the commonest input.

### Lines

| File | Helpers | Tests |
|---|---|---|
| `tests/uniform/test_frame_ranks.py` | 84 | 108 |

Lines that are not blank, docstrings included; `setUp`, `small_ranks` and `assert_refused` count as helpers.

The faulty copies and the scripts are in the scratch folder `p47_check` (`plant.py`, `plant2.py`, `battery.py`, `show.py`, `seeds.py`).
