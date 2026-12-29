# Tests of alignment: `tangent_align_augmented`, `aligned_augmented_frame`

`tests/uniform/test_alignment.py` (25 tests, six of them expected failures, findings 1 and 2) and `tests/uniform/test_backend_alignment.py` (20 tests). Together about 7 seconds. They also pass at twelve other seeds.

What the functions compute on valid input came out right everywhere I looked: every step, and every pass of the loop, agrees with the definition in dense matrices.

## Findings

**1. An old frame that is not orthonormal, or not tied, gives a wrong answer silently.** Both frontend functions need an orthonormal frame, and with `sharing=` one whose modes of a group have equal `D`. Neither signature says so, and nothing checks it in safe mode. The backend signatures do say it. The result is stated to be an orthonormal frame, and is not. In the untied case the old `D` of the later modes is replaced by that of the first, so the frame no longer holds the old point.

```python
np.random.seed(0)
old, m = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1)))
D, U, L, R = old.frame.supercores
target = (3, 4, 3), (1, 3, 3, 1), None, None, (5, 5, 5, 5)                    # no hint and no projection: max_passes=0

frame, masks, _ = ut3.aligned_augmented_frame(ut3.UT3FrameSupercores(1.5 * D, U, L, R, old.shape), m, *target, max_passes=0)
ut3.frame_is_orthogonal(frame, masks)                                          # False

frame, masks, _ = ut3.aligned_augmented_frame(old.frame, m, *target, max_passes=0, sharing='aba')     # D[0] and D[2] differ
p = ut3.base_point_at_augmented_frame(old, frame, m, masks)
np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(p, masks)), ut3.to_dense(*ut3.base_point_to_ut3(old, m)))      # False: another tensor
```

`test_a_frame_that_is_not_orthonormal` and `test_shared_modes_that_are_not_tied`, for each function, are expected failures. They hold if the input is refused, and also if the work is done: the result is then an orthonormal frame that spans the old vectors. `augmented_base_point` states and checks its own `tied if sharing`. The ragged `fv_aligned_augmented_frame` lets the frame that is not orthonormal through in the same way.

**The signature test mode reports this too, and would fail CI**: two new findings, `return[#] does not have what its type states: orthonormal frame`, one for each function, because the tests above pass such a frame. The two keys go on `tests/comment_test_mode_findings.json` when the files are brought in.

**2. An old point whose ranks are not minimal is refused, though its signature says "whatever its ranks".** The frontend first lowers the target to ranks that a manifold has. That can take it below the ranks of the old frame, and then it is refused with "the target ranks must contain the old structure", which the ranks given do.

```python
x, xm = ut3.randn((4, 5, 6), (2, 3, 2), (1, 1, 1, 1))                          # Tucker rank 3 between two bonds of 1
p, pm = ut3.MANIFOLD.base_point(x, xm)
ut3.aligned_augmented_frame(p.frame, pm, (3, 3, 2), (1, 1, 1, 1), None, None, (4, 4, 4, 4), max_passes=0)      # ValueError
```

The backend function takes these ranks and is right. `tangent_align_augmented` does the same to its output ranks, and `augmented_base_point`, not of this family, to its target. `test_old_ranks_that_are_not_minimal` and `test_output_ranks_of_an_old_frame_that_is_not_minimal` are expected failures. They assume that such ranks are kept; lowering them no further than the old frame's would also do that.

**3. The refusal of a wide boundary leg by `ufv_aligned_augmented_frame` ends with a wrong hint**: "The call fits with shape and tucker_ranks exchanged. Were they given in the other order?" The first part of the message is right.

**4. Two docstrings define the function by the ragged one.** `utv_align_augmented_frame` is "the uniform twin of `tv_align_augmented_frame`", with no statement of what a step is, and `ufv_aligned_augmented_frame` likewise. The frontend ones send the reader to the ragged pages for the method.

**5. The documentation and the code disagree on whether the pass that lowers the ranks can stop the loop** (found by the checker). `docs/aligned_augmented_frame.md`, `docs/padded_frame_cone.tex` and the ragged docstring say that it never does. With `alternate=False` it does when it moves less than `tol`, on both layers: with `tol=10` the loop ends right after it. With `alternate=True` it does not. I cannot tell which is meant, and `test_stop` holds either way.

Smaller: `docs/aligned_augmented_frame.md` calls the movement the largest "over the stores"; it is over the edges of every store.

## Results that stand only in the tests

- **A step in dense matrices** (`assert_step`). The argument stands at the head of both files, and the checker agrees with it. The code agrees at every cut, to 1e-7, in more than 1000 comparisons.
- **A hint of the ranks gained is captured whole, at the sizes of the test** (`test_captures_a_hint_that_fits`). The argument is the checker's and is in the docstring: the default oversampling makes the working ranks full there. It is not true in general.

## What the older tests check that is left out

| Older check | Why not here |
|---|---|
| Equality with the ragged step, loop and pass counts, and with the old classes; equal bits | the expected value is the definition |
| Zeros in place of junk give equal bits | all inputs hold junk |
| Gauged and other coordinates of one tangent give the same spaces | the definition reads only the tensor, and the coordinates drawn are not gauged |
| Numbers in the new slots of the end cores are dropped | such a frame is not an augmented one |
| The order of the letters of `update` reaches the kernel sorted | internal; `RU` is a case of `test_update` |
| The stop rule on invented movements, a nan among them | needs the kernel replaced; `test_stop` reads the rule from a real run. That a nan never stops the loop is therefore not tested |
| The aligned frame captures more of the hint than the start | the fixed point and the passes are tested; on trees this is measured and not a theorem |
| The old point at the new frame | `base_point_at_augmented_frame`; here the old vectors are compared one by one |
| `use_jit`, jax masks | belong to `tests/test_dispatch.py` |

Taken from them: masks that count no frame of a T3 are refused.

## The fault script

One line is not seen: `ignore:use_jit`. No test compiles, so none gives it. `force:use_jit=True` turns red because the tests record what `project` is given in Python lists, which a trace does not allow; it says nothing about the numbers.

```
target: t3toolbox.uniform.augmented_frames.tangent_align_augmented
tests:  tests/uniform/test_alignment.py
  unchanged                            green    5.6 s
  forget:masks                         red      8.7 s   wanted red    seen
  ignore:tucker_ranks                  red      4.7 s   wanted red    seen
  ignore:tt_ranks                      red      4.7 s   wanted red    seen
  ignore:sharing                       red      4.7 s   wanted red    seen
  ignore:update                        red      5.1 s   wanted red    seen
  nudge                                green    4.8 s   wanted green  ok
  junk                                 green    4.7 s   wanted green  nothing to change
target: t3toolbox.uniform.augmented_frames.aligned_augmented_frame
tests:  tests/uniform/test_alignment.py
  unchanged                            green    5.3 s
  forget:old_masks                     red      6.5 s   wanted red    seen
  ignore:sharing                       red      4.9 s   wanted red    seen
  ignore:oversampling                  red      5.2 s   wanted red    seen
  ignore:oversampled_passes            red      5.1 s   wanted red    seen
  ignore:max_passes                    red      5.8 s   wanted red    seen
  ignore:tol                           red      5.0 s   wanted red    seen
  ignore:alternate                     red      4.5 s   wanted red    seen
  force:alternate=False                red      4.4 s   wanted red    seen
  ignore:seed                          red      4.3 s   wanted red    seen
  ignore:use_jit                       green    4.6 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:use_jit=True                   red     15.7 s   wanted red    seen
  nudge                                green    4.9 s   wanted green  ok
  junk                                 green    4.9 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.uniform_augmented_frames.utv_align_augmented_frame
tests:  tests/uniform/test_backend_alignment.py
  unchanged                            green    4.1 s
  forget:frame_masks                   red     15.4 s   wanted red    seen
  ignore:tucker_ranks                  red      4.5 s   wanted red    seen
  ignore:tt_ranks                      red      4.5 s   wanted red    seen
  ignore:sharing                       red      4.2 s   wanted red    seen
  ignore:update                        red      4.4 s   wanted red    seen
  nudge                                green    3.8 s   wanted green  ok
  junk                                 green    3.9 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.uniform_augmented_frames.ufv_compact_frame
tests:  tests/uniform/test_backend_alignment.py
  unchanged                            green    4.0 s
  forget:frame_masks                   red      9.2 s   wanted red    seen
  nudge                                green    3.8 s   wanted green  ok
  junk                                 green    3.9 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.uniform_augmented_frames.ufv_aligned_augmented_frame
tests:  tests/uniform/test_backend_alignment.py
  unchanged                            green    4.1 s
  forget:old_frame_masks               red      8.3 s   wanted red    seen
  ignore:sharing                       red      3.9 s   wanted red    seen
  ignore:oversampling                  red      4.7 s   wanted red    seen
  ignore:oversampled_passes            red      4.5 s   wanted red    seen
  ignore:max_passes                    red      5.0 s   wanted red    seen
  ignore:tol                           red      4.4 s   wanted red    seen
  ignore:alternate                     red      4.0 s   wanted red    seen
  force:alternate=False                red      4.3 s   wanted red    seen
  ignore:seed                          red      4.0 s   wanted red    seen
  ignore:use_jit                       green    3.8 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:use_jit=True                   red     14.4 s   wanted red    seen
  nudge                                green    4.1 s   wanted green  ok
  junk                                 green    4.0 s   wanted green  nothing to change
```

By hand I also planted five in the backend: the part of the messages outside the far frame dropped, the end cores losing their old block, the leftward messages dropped, a pair stopping on either movement, and the legs' slots moved to the front. Each turns the backend file red. The first and the fourth I also ran on the frontend file, and it turns red. This was before the revision below.

## The guidance page and the reference module

- `random_frame` cannot make an augmented frame, whose old vectors have no part in the new slots beside them. `augmented_frame` in both files does it, on top of `random_masks` and `orthonormal_frame`. The families of `augmented_base_point` and `base_point_at_augmented_frame` may want it.
- `bases`, `cuts`, `assert_step`, `projection` and the two generators, about 140 lines, stand in both files, as other families do. That is much to keep twice; `bases` and `cuts` could go to the reference module if another family needs them.
- `test_passes` holds the loop to its documented schedule, pass by pass. A pass is compared from the frame it was given, so nothing drifts, but another schedule that is as good would fail it.

## After the check

The checker's report is `alignment_check.md`; the names of the faults and marks are its. The frontend file had 22 tests and 424 lines, and has 25 and 482; the backend file had 20 tests and 492 lines, and has 20 and 523.

**Changed.** I planted the five unseen faults and the four late ones again in a copy of the library. All but `late_truncating_never_stops` now turn a test red.

| Item | What was done |
|---|---|
| the four expected failures of finding 1 | each holds if the call raises `ValueError`, or if the result is an orthonormal frame that spans the old vectors. I tried both kinds of repair with a wrapper around the functions, and all four hold under each; in the second, untied modes were simply not shared |
| `tiny_hint`, G1 | a vector scaled by 1e-10 in `test_definition`, both files |
| `group_short_counts_twice`, G2 | `sharing='abaab'` in `test_sharing` of the step, both files |
| `group_third_mask`, C4, C1, `late_mode_sizes` | `test_refuses_modes_that_cannot_share`, backend: a group of three, in which the size or the old slots of one mode differ, and nothing else. In the loop the modes of two sizes now have equal masks |
| `fe_step_ranks_unshared`, `fe_loop_ranks_unshared`, G3 | `test_ranks_that_only_a_shared_factor_has`, for each frontend function |
| `late_frame_ranks`, `late_right_ranks`, C2 | one slot too many in each of the four stores, in the old block and in the new |
| G4 | `test_refuses_one_kind_of_ranks_alone`, frontend |
| G5 | a stack in `test_sharing` of the step, both files |
| C5 | `test_stop` leaves out the pass that lowers the ranks; the disagreement is finding 5 |
| D1, D2 | the arguments are in the files |
| E2 | the lines on the new slots are rewritten, with the slots named |
| F1 | the case is gone, and with it the wrong name "minimal ranks" |
| B2 | the patterns name a store or an argument |

**Not taken.**

| Item | Why |
|---|---|
| `late_truncating_never_stops` | the documentation asks for what this fault does (finding 5) |
| A1, B1 | the schedule is the documented meaning of the options, and a pass has to know its stores and ranks to be checked; the checker would keep it too |
| C3 | without masks, legs of 1 allow nothing more in the step |
| E1 | it is the definition of the function |
| E3 | `projection` is needed by `test_stop` and `test_captures_a_hint_that_fits` anyway, and with it the passes are those of a real run |
| `left_onto_padding`, `compact_first_element`, `compact_leg_cut` in the frontend file | the backend file sees them, and compaction is a backend function |
