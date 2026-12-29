# Tests of the ranks of a frame and the dimension

`tests/uniform/test_frame_ranks.py`: 15 tests, 5 seconds. The same at eight other sets of seeds, and no finding in the mode that checks signatures.

## Findings

### 1. `tangent_space_dimension` is not the dimension of the tangent space where the ranks of the frame are not those of a frame of a T3

It computes the dimension of the manifold from the ranks of `D`, the left ranks at bonds `0..d-1` and the right rank at bond `d`. The right ranks inside
the chain and the up ranks are not read. At the frame of a T3 that is right: 150 frames of random ranks, minimal or not, agreed with the dense span of
the tangent vectors. A `UT3FrameSupercores` with its masks may have any ranks, though, and nothing says that this function needs those of a T3. Two orthonormal
frames, the second with the ranks and mode sizes of the first in mirror image:

| shape | down | up | left | right | the function | dense span |
|---|---|---|---|---|---|---|
| (3, 4) | 2 2 | 1 2 | 1 2 1 | 1 1 1 | 10 | 9 |
| (4, 3) | 2 2 | 2 1 | 1 1 1 | 1 2 1 | 6 | 9 |

```python
rng = np.random.default_rng(0)
ranks = [np.array(k) for k in ((2, 2), (1, 2), (1, 2, 1), (1, 1, 1))]
masks = ut3.UT3FrameMasks(*(ref.random_masks(rng, len(k), (), 3, k) for k in ranks))
frame, _ = ref.random_frame(rng, (3, 4), orthonormal=True, masks=masks)
ut3.tangent_space_dimension(frame, masks)                                        # 10
v = ref.random_tangent(rng, frame, masks, K=(30,))
np.linalg.matrix_rank(ref.dense_tangent(v, masks).reshape(30, -1), tol=1e-9)     # 9
```

The left and right ranks are not the only cause. The reader's example: with `left = right = (1, 2, 2, 1)`, `down = (2, 3, 2)` and `up = (2, 1, 2)` on
`(4, 5, 6)`, the function returns 30 and the tangent vectors span 26.

The docstring says two things that part ways here: "the dimension of the tangent space at the frame", and "that of the manifold of Tucker tensor trains
of the frame's shape and ranks". I saw no library function return such a frame, but did not search for one. What is right here is not decided and is with the
maintainer, so no test covers it: the tests of the dimension use the ranks of a frame of a T3, where both readings agree. The ways out:

- say in the docstring that the ranks are read as those of the frame of a T3;
- count the gauged coordinates from all four ranks, which holds at every orthonormal frame:
  `sum_i nU_i (N_i - nD_i) + sum_{i<d-1} (rL_i nD_i - rL_{i+1}) rR_{i+1} + rL_{d-1} nD_{d-1} rR_d`. It is my own derivation; it gives 9 in both
  rows and 26 in the reader's example, and agreed with the dense span at 60 of 60 random orthonormal frames. It is the unshared case only.

`docs/numerical_contracts.md` ("the formula matches the true tangent-space dimension for any ranks") has the same limit.

### 2. `frame_minimal_ranks` depends on the side in the same case

For the two frames above it returns `(2, 2), (1, 2, 1)` and `(1, 1), (1, 1, 1)`, which are not mirror images. "The ranks of the frame" has no one
meaning there, so I could not determine what it should return, and there is no test. `frame_has_minimal_ranks` is right: `False`.

## Results that stand only in the tests

- **The ranks of the frame at a T3** (`frame_ranks` in the test file): each of the four cores has no more orthonormal columns than rows, applied along the
  left sweep and then the right one. It makes the inputs, and in `TestFrameHasMinimalRanks.test_definition` it is part of the expected value. It is the
  same recurrence as the backend's `compute_orthogonal_representation_ranks`, written again from the sweeps; `test_one_rank_that_is_off` does not use it. The
  reader compared it with the masks of `orthogonal_representations`: equal for 150 of 150 random T3s.
- **The dimension with tied factors** is the rank of the derivative of the map from the cores to the tensor, at random cores. The rank of a polynomial map's
  derivative at a generic point is the dimension of its image, and the image is, up to a set of lower dimension, the manifold of the minimal ranks. So the
  cores need not have minimal ranks.
- **The tangent vectors at random `D, U, L, R` that do not come from one T3** span a space of the dimension it has at a T3 of these ranks. A change of basis on
  each edge makes the frame orthonormal and keeps the span, and at an orthonormal frame the dimension is the count in finding 1, which reads ranks only.

## The older tests

I read the older classes named in the brief just before writing mine, not after, except those of `tests/backend/test_ranks.py`. The expected values here come
from dense tensors all the same.

| They check | Here |
|---|---|
| agreement with the ragged frame, and with the backend's formulas | not wanted: the expected value is dense |
| `has_numerically_minimal_ranks` | not in this family |
| the dimension has the stack of the frame, not that of the tangent vectors | the function takes no tangent vectors; its shape is compared with the frame's stack |
| a squashed frame is not minimal | `test_one_rank_that_is_off`: one rank off at each of the 14 edges, the boundary legs among them |
| a T3 of rank 0 | a bond and a Tucker edge of rank 0 |
| numbers worked by hand; one group of all modes; the reduction done twice changes nothing; the backend's own argument forms | tests of the backend functions, which are another family |

## The fault script

The same table for all three functions. No line needs an answer.

| Change | Tests | Wanted | |
|---|---|---|---|
| `forget:masks` | red | red | seen |
| `ignore:sharing` | red | red | seen |
| `nudge` | green | green | nothing to change: integers and booleans |
| `junk` | green | green | nothing to change: no arrays with padding are returned |

## The guidance page and the reference module

- `edge_ranks` raises on a tensor with a boundary leg of size 0 (`reshape(0, -1)` in `unfolding`), so a leg of rank 0 is not tested here.
- `random_frame(orthonormal=True)` draws left and right ranks independently, so nearly all its frames are those of finding 1 (the dimension differed at
  97 of 100). A test of something that holds only at the frame of a T3 needs masks of its own, as here; a line in its docstring would help.

## After the check

The reader's report is `frame_ranks_check.md`. All of its 31 faults are now seen, the five that were not (`a07`, `e01` to `e04`) among them, and `a05` and `a06` by a
number and not only by a refusal. The fault script gives the same tables as above.

| Mark | What changed |
|---|---|
| A, `a05`, `a06`, `e01` | a Tucker rank above its mode size, for each of the three functions. The frame is the one that the cores of a T3 are themselves (`own_ranks`) |
| B, `a07`, `e02` | `masks=None` on a stack for all three, and with four different widths for `frame_minimal_ranks` |
| C, `a01` | a named case of the dimension with a leg wider than the network can fill |
| D | the line "smaller than without sharing" is gone. The case without a stack, where a mode alone could use 2 of 3 ranks, is what it was for |
| E | the expected failure is gone, and the finding stays |
| F | the argument for the dimension at random cores stands in the test that uses it, and the one for tied vectors in the other |
| G | the docstring of `frame_ranks` says that the right sweep starts from the bonds that the left one leaves |
| H | the last core `H` is drawn as an array of its shape |
| I | `many_ranks` has no element set by hand. That case is a test of its own, `test_a_group_loses_a_rank_to_the_bonds`, with its ranks written out |
| missing claims 3 to 5, `e03`, `e04` | `frame_has_minimal_ranks` with one mode and with rank 0 (`test_single_frames`), and `sharing` without a stack for all three |

Not taken:

- **`masks=None` with `rL != rR` for the other two functions** (part of B). With two or more modes, every inner bond then has different left and right ranks, which
  no T3 gives: for the dimension that is the open question of finding 1. With one mode the dimension is the same with the two legs exchanged, and
  `frame_has_minimal_ranks` is `False` either way. All three fill in the masks by the one function `_given`, which the test of `frame_minimal_ranks` covers.
- **`frame_ranks` stays** (G), though it repeats a recurrence of the backend. It makes the inputs, the reader found it right by another route, and
  `test_one_rank_that_is_off` and `test_single_frames` give the answers of `frame_has_minimal_ranks` by hand.
