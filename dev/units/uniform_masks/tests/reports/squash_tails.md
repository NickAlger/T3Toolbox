# Closing the legs: `squash_tails` of a T3, a frame, a point, a tangent

`tests/uniform/test_squash_tails.py` (23 tests) and `tests/uniform/test_backend_squash_tails.py` (15 tests), about 3 s together. All pass, also at three other sets of seeds, and signature test mode has no new finding. On ordinary inputs the nine functions compute what they state.

## Findings about the library

**1. A leg stored with no slots cannot be closed, and the error is a bare `IndexError`.** Small: the constructor `ut3.randn` stores at least one slot even at rank 0, so this takes supercores built by hand. A leg of rank 0 that has slots is fine, and is tested.

```python
z = ut3.UT3Supercores(np.zeros((2, 3, 4)), np.zeros((2, 0, 3, 0)), (4, 4))      # r = 0
ut3.to_dense(z, None)          # zeros, as it should be
ut3.squash_tails(z, None)      # IndexError: index 0 is out of bounds for axis 0 with size 0
ut3.norm(z, None)              # the same error: it squashes first
```

The statements "the closed leg has the one real slot 0" and "the widths stay" cannot both hold here, so I could not say what `squash_tails` should return, and wrote no test. `norm` has a clear answer, 0. The error comes from `_tt_squash_tails_uniform`, `np.eye(0)[0]`.

**2. The two functions of the masks accept a closing vector of the wrong width.** Their signatures state `(r,) | C+(r,)`; a wrong stack is refused, a wrong width is not. The docstrings say that only whether the argument is `'open'` is read, so the masks returned are right. Signature and code differ; the functions of the supercores do refuse it. The tests of those two functions ask for the refusal of a wrong stack and a wrong word, and leave the width out.

```python
ut3_squash_tails_masks(masks, np.ones(3))      # r = 5: no error. The same in ufv_squash_tails_masks
```

**3. The refusal of a wrong width does not name the function.** `the left boundary vector has shape (3,); the leg is 5 slots wide, ...`, where every other refusal here starts with the function and the argument, `squash_tails: left_boundary ...`. It is `_require_leg_width` in `ut3_masking.py`. The tests ask only that the message names the side.

**4. Which error another word raises is said in two ways.** `squash_tails(x, masks, 'closed')` raises `TypeError`, from `match_types`. The docstring of `tt_boundary_is_open`, which the argument reaches next, says `ValueError` for another string, and its code does that, but a call through these functions never gets there. The tests here accept either. Other files of `tests/uniform/` ask for `TypeError`.

## Results that stand only in the tests

One, elementary. A T3 `(B, G)` is a point as it stands, with `D = Vc = B` and `U = L = R = Hc = G`: each of its `2d` chains is the chain of the T3 itself. It gives a point whose centers agree without an orthogonalization (`test_every_center_gives_the_closed_tensor`).

## What the older tests check that these do not

| Older test | What is left out, and why |
|---|---|
| `test_boundary_rule_frames.py`, `test_the_two_lines_that_close_a_point` | closing a point, then `base_point` and `transport`: a claim about those two, on orthonormal frames |
| the same file, `is_consistent()` of a squashed point | replaced by its meaning: each center gives the closed tensor |
| `test_boundary_arguments_ut3.py`, the `to_dense` tests and `test_the_uniform_layer_keeps_wide_legs` | other functions, tested in their own families |
| `test_uniform_tucker_tensor_train.py::TestExactOutputMasks` | `squash_tails` is a step there towards `direct_sum` and `t3svd` |

The rest is covered, `TestLegsStay` too, which has `squash_tails` with both ends open as a row. Reading them added no case.

## `tools/planted_faults.py`

Every planted fault is seen, and every allowed change leaves the tests green.

| Function | `forget:masks` | `ignore:left_boundary` | `ignore:right_boundary` | `nudge` | `junk` |
|---|---|---|---|---|---|
| `squash_tails` | seen | seen | seen | ok | ok |
| `frame_squash_tails` | seen | seen | seen | ok | nothing to change |
| `base_point_squash_tails` | seen | seen | seen | ok | nothing to change |
| `tangent_squash_tails` | seen | seen | seen | ok | nothing to change |
| `ut3_squash_tails` | no masks | seen | seen | ok | nothing to change |
| `ut3_squash_tails_masks` | seen | seen | seen | nothing to change | nothing to change |
| `ufv_squash_tails` | no masks | seen | seen | ok | nothing to change |
| `ufv_squash_tails_masks` | seen | seen | seen | nothing to change | nothing to change |
| `utv_squash_tails` | no masks | seen | seen | ok | nothing to change |

The script puts junk only in the padding of a returned T3, so for a frame, a point and a tangent it checked nothing. Those tests read every result through the masks returned.

## The guidance page and the reference module

- The backend functions of the supercores state that the other slots of a closed leg are zero. They take no masks, so to them those slots are not padding but part of the result, and the backend tests compare every slot. The guidance page's "Padding" section supports this reading but has no example of it.
- Four small helpers (`closings`, `is_open`, `form`, `misfits`) are written in both files. `at`, what closes the leg of one stack element, is by now also in several other files of `tests/uniform/`, and could move to the reference module.

## After the check

`squash_tails_check.md` has the faults and the marks. The revised files see all the faults that it lists as not seen: `f05`, `v07`, `x1` and `x5` in the frontend file, and `a01`, `a05`, `f05`, `f06` in the backend file. Every other fault is still seen where it was. `t02` stays green in the frontend file, rightly: it changes padding only.

| Item | What changed |
|---|---|
| `f05`, `a01`, W3 | the frame table has legs of rank 0, and the test of the masks of a frame goes through that table. In the backend file the default is tested on legs of rank 0 |
| `v07`, M1 | `test_refuses_a_covector` |
| `a05`, `f06`, W4 | the backend tests of the masks compare with a copy taken before the calls |
| `x1` to `x4`, W1 | the tests of the default also ask that the masks are those of closed legs |
| `x5`, W2 | the vector of another stack has the shape `(1, r)`, which numpy would broadcast |
| C | the sources disagree, so the tests accept `TypeError` or `ValueError`. It is finding 4 |
| S1, S2 | the class and the masks of a point and of a tangent are a test of their own |
| D1 | `test_open` has only the pairs with an open leg |
| M2 | the two functions of the masks have a test of what they refuse |

Not taken:

- **H1, H2, the helpers.** `closed_frame_blocks` and the backend's `closed` are the definition written in numpy, and each is the expected value of several tests. Written out in each test they would be longer to read, and the frame's four cores would hide the claim.
- **D2, that the centers agree after closing follows from the definition.** The test stays, as the one that says what closing a point is for.
- **P** asks for no change.

The fault script was run again on the nine functions, with the table above as its result.
