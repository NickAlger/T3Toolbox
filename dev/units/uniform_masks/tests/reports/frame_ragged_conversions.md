# To and from the ragged layer: frames, points, vectors, covectors

`tests/uniform/test_frame_ragged_conversions.py` (26 tests) and `tests/uniform/test_backend_frame_ragged_conversions.py` (23 tests), all green; about 3 s together.

What they claim: the real blocks of the uniform object, read by the reference module, are the ragged arrays, core by core, at each place of the stack `K + C`. That is stronger than equal tensors, and it also covers covectors, which have no tensor, and points whose centers are any numbers.

## Findings about the library

No wrong numbers. Two statements about the default widths are false for some frames.

**1. `t3coordinates_to_ut3coordinates` does not always have the default widths of `t3frame_to_ut3frame`.** Both docstrings say it does. The bond `right[0]` is on no coordinate. When it is the widest right bond, as at the frame of a T3 with a wide left leg, the widths differ:

```python
p = t3t.MANIFOLD.base_point(t3t.TuckerTensorTrain.randn((5, 6, 7), (3, 3, 3), (4, 2, 2, 1)))
ut3.from_t3frame(p.frame)[0].rR                                 # 4
t3coordinates_to_ut3coordinates(p.centers)[1].shape[-1]         # 2
```

The same happens on the left when `rL[d]` is the widest of all, which a frame of any cores can have. The code comment "covers rL[d], which is at most rR[d]" holds at the frame of a T3 only. The coordinates cannot show these two ranks, so it is the docstrings that need changing. `t3tangent_to_ut3tangent` passes the frame's widths on and is right. The tests assert the widths that the signature's comments state.

**2. The frontend's comment on the default of `rL` is incomplete.** The four `from_t3*` say `default max(rL[i])`, and "by default the largest of each kind". The backend takes the largest of the left ranks and `rR[d]`, and says so:

```python
f = t3t.MANIFOLD.base_point(t3t.TuckerTensorTrain.randn((5, 6, 7), (3, 3, 3), (1, 1, 1, 8))).frame
u, m = ut3.from_t3frame(f)
m.left_ranks, m.right_ranks, u.rL                               # [1 1 1 3] [1 1 1 8] 8
```

The frontend tests use ranks at which the two statements agree, so they do not decide between them. The backend tests have a frame with the wide right leg. The frontend comments also leave out that a rank width is at least 1; only the backend tests assert that.

## Results that stand only in these tests

None: no bound and no identity.

## What the older tests check that these do not

| Older check | Why not here |
|---|---|
| Round trips, exact to the bit | Each direction is tested by its definition, which gives the round trip |
| Dense tensors before and after | They follow from equal blocks |
| The widths given by position, `from_t3tangent(v, 8, 7, 5, 6, 3)` | The order of the parameters is in the signature. The backend's own call by position is covered |
| The wording `N=5 is too small ... >= 6` | The type of the error and the name of the width are tested |
| `pair`, `riesz`, `allclose` on gappy masks (`TestGappyAndVaryingRanks`) | Other functions; the converters only prepare their inputs. Gaps and ranks that vary over the stack are in the inputs of `to_*` here |
| `tests/test_ut3.py::TestTangents` | It calls none of these functions |

Also left out: that vectors at one frame share its arrays (docstring of `ut3tangent_to_t3tangent`), which is about memory and not about the result; and the `TypeError` for traced masks, since these tests do not compile.

## The fault script

Every fault was seen, and no allowed change turned a test red, so no line needs an answer. The tables are of the revised tests.

| Function | Faults, all red | `nudge` | `junk` |
|---|---|---|---|
| `from_t3frame`, `from_t3basepoint`, `from_t3tangent`, `from_t3cotangent` | `ignore:` `N`, `nD`, `nU`, `rL`, `rR` | green | nothing to change |
| `to_t3frame`, `to_t3basepoint`, `to_t3tangent`, `to_t3cotangent` | `forget:masks` | green | nothing to change |
| `t3frame_to_ut3frame`, `t3coordinates_to_ut3coordinates`, `t3tangent_to_ut3tangent` | `ignore:` `N`, `nD`, `nU`, `rL`, `rR` | green | nothing to change |
| `ut3frame_to_t3frame`, `ut3tangent_to_t3tangent` | `forget:frame_masks` | green | nothing to change |
| `ut3coordinates_to_t3coordinates` | `forget:masks` | green | nothing to change |

`junk` knows the padding of a T3 only. So I ran both files once with `_pad_stack` filling the padding with junk of size 1e3 instead of zeros: green.

Also green: both files at twelve other sets of seeds, and the signature check on these files (0 findings).

## The guidance page and the reference module

- The two things missing from the reference module, `random_frame` with masks given and `coordinate_blocks` of a point, are there now and are used.
- The small helper `elements`, which reads nested tuples, now stands in four files; so does the comparison of families of arrays (`assert_same`, `assert_same_cores`).

## After the check

The reader's page is `frame_ragged_conversions_check.md`. Changed:

- **Rank 0 inside a frame** (`a05`, `g01`) and **a stack axis of size one** (`a07`, `g05`): both are now among the inputs of all six functions to the ragged layer, `frames_to_convert`, and of the backend test of the coordinates. The faults are seen in both files.
- **A given `rL` that holds the left bonds and is less than the right leg** (`g02`): a case of every test of widths. Seen in both files.
- **The default widths** are a test of their own in the backend, with the expected numbers written out: ordinary ranks, a wide right leg, every rank 0. The `from` definitions now claim the blocks and which slots are real. In the frontend the default widths are asserted in `test_widths` only, at ranks where the comment in the signature is true, and the claim "at least 1" is gone.
- **`assert_hard`** is gone. The masks with rank 0 are written out: the last slots of each edge are the real ones, and the ranks differ over the stack at every edge. So the case does not depend on a draw.
- `pair_blocks` is gone, and the test of the coordinates no longer unpacks two things in one line. `test_masks_that_do_not_fit` states its one claim: whatever is not a `UT3FrameMasks` of the frame's layout is refused, except `None`.

Not taken:

- **`b06` in the frontend** (the default `rL` does not cover the right leg). The signature there says `max(rL[i])`, which is what the faulty copy does. A test would settle finding 2 quietly. The wide right leg is among the frontend's inputs now, and the backend file sees the fault. Once the comment is corrected, one more case in the frontend's tests of widths is enough.
- **`g04`** (the vectors at one frame share its arrays). A copy gives the same objects; it is a statement about memory.
- **The `TypeError` for traced masks.** These tests do not use jax.
- **The shared classes `_FromRagged` and `_ToRagged`.** The alternative is each test three times. `tests/uniform/test_ragged_conversions.py` is laid out the same way.
- **Blocks and real slots in one test.** The masks are read to get the blocks, and `b01` shows that they need the second statement beside them.
- **Bare masks and masks left out in one table with the misfits.** They are the same claim, and `test_frame_objects.py` has the same table.
