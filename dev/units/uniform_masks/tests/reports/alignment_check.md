# Alignment, `tangent_align_augmented` and `aligned_augmented_frame`: a check of the tests

Checked: `tests/uniform/test_alignment.py` (frontend, 22 tests, six of them expected failures) and `tests/uniform/test_backend_alignment.py` (backend, 20 tests).

- 39 faults were planted. The frontend file sees 30, the backend file 32. **Five are seen by neither**: three concern `sharing`, one very small vectors, one the check of a group of three.
- Four more were planted after reading the tests, to try a suspicion. None of the four is seen. They are listed apart.
- I found no wrong number in the library on valid input, also where the tests do not go (a stack together with sharing, ranks given in two forms). One disagreement between the documentation and the code
  turned up (C5).
- On the unchanged library both files pass at their own seeds and at ten others. The six expected failures fail for the reasons they state.

## 1. The faults

Each is an edit of a copy of `t3toolbox/`. With inputs of my own I checked that each changes a result or a refusal. Every run printed which copy it imported.

All are in `backend/algebra/uniform_augmented_frames.py`, but for the four `fe_`, which are in `uniform/augmented_frames.py`. The backend file does not test those, and the frontend file does not test
`ufv_compact_frame` by itself, so "not seen" there is no reproach.

Three faults of my first list changed nothing and were exchanged for others: two before I read the tests, and one, now `mixed_zero_stack`, after. One more, a narrower block of new bond slots
in the loop, gave another basis of the same spaces and is not counted.

| Fault | What is wrong | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `step_coords_junk` | the padding of the coordinates is read | step | seen | seen |
| `step_frame_junk` | the padding of the frame is read | step | seen | seen |
| `new_block_gaps` | the new real slots of the input are taken to come first | step | seen | seen |
| `pins_by_width` | the old vectors are counted by the width of the old block | step | seen | seen |
| `gauge_dependent` | part of the far message is dropped: the answer depends on the gauge of the coordinates | step | seen | seen |
| `down_no_right_env` | `D`: what the right side sends from outside the frame is dropped | step | seen | seen |
| `left_message_lost` | left sweep: the message of the core before is dropped | step | seen | seen |
| `large_hint` | the content is not scaled, so a large one is taken for old vectors | step | seen | seen |
| `tiny_hint` | content of norm below 1e-8 counts as none | step | **not seen** | **not seen** |
| `left_onto_padding` | `L`: a completion may land on padded slots | step | not seen | seen |
| `old_block_flipped` | the old vectors of `U` change sign | step | seen | seen |
| `up_transport_stale` | `U` not updated: its old cores are kept, though the slots beside them have turned | step | seen | seen |
| `right_follows_left` | `R` is updated when `'L'` is asked for | step | seen | seen |
| `trunc_keeps_last` | lower ranks: `D` keeps the last directions, not the leading ones | step | seen | seen |
| `ranks_first_element` | ranks for each element: those of the first are used for all | step | seen | seen |
| `one_rank_ignored` | only one of `tucker_ranks`, `tt_ranks` given: ignored, not refused | step | not seen | seen |
| `move_no_up` | the movement leaves out `U` | step | seen | seen |
| `move_over_stack` | the movement is the largest over the stack | step | seen | seen |
| `group_first_member` | sharing: only the first mode of a group is read | step | seen | seen |
| `group_short_counts_twice` | sharing: beside a longer group, the first mode of a shorter one counts twice | step | **not seen** | **not seen** |
| `group_third_mask` | sharing: the third mode of a group is not checked | step | **not seen** | **not seen** |
| `one_mode` | `d = 1` fails | step | seen | seen |
| `zero_right_end` | from the zero tensor: `right[0]` stays zero | step | seen | seen |
| `mixed_zero_stack` | `left[d-1]` stays zero unless every element of the stack is the zero tensor | step | seen | seen |
| `compact_legs_moved` | the slots of the two boundary legs are moved to the front | compaction | seen | seen |
| `compact_outer_kept` | `right[0]` and `left[d]` are not compacted | compaction | seen | seen |
| `compact_order` | the real slots of `D` come out in reverse order | compaction | seen | seen |
| `compact_first_element` | the slots of `U` are read from the first stack element | compaction | not seen | seen |
| `compact_leg_cut` | a real slot of a leg past the width is dropped, not refused | compaction | not seen | seen |
| `loop_over_cap` | the oversampled passes may use up `max_passes`, and one more is made | loop | seen | seen |
| `loop_stop_either` | a pair stops when one of its two movements is small | loop | seen | seen |
| `loop_no_final` | the odd last pass is left out | loop | seen | seen |
| `loop_single_no_stop` | `alternate=False` never stops on `tol` | loop | seen | seen |
| `loop_moves_uncut` | `movements` has the length `max_passes`, with nan at the end | loop | seen | seen |
| `loop_nothing_to_add` | nothing to complete: the old frame is not brought to the widths asked for | loop | seen | seen |
| `fe_loop_not_lowered` | the loop: ranks that no manifold has are not lowered | frontend | seen | not seen |
| `fe_step_not_lowered` | the step: the same | frontend | seen | not seen |
| `fe_loop_ranks_unshared` | the loop: the ranks are lowered as if nothing were shared | frontend | **not seen** | **not seen** |
| `fe_step_ranks_unshared` | the step: the same | frontend | **not seen** | **not seen** |

### The five that no test saw

They stay unseen at other seeds (one to three tried for each). The generators below are those of the test files.

| Input | Right | With the fault |
|---|---|---|
| `tiny_hint`: `augmented_frame(rng, OLD, NEW)` and `1e-10` times a random `v` | the same step as for `v`, movement 1.1611 | movement 0.9797; the new vectors miss the leading directions by 0.7 |
| `group_short_counts_twice`: shape `(5, 4, 5, 5, 4)`, `sharing='abaab'`, from `n = 1`, `r = 1` to `n = 2`, `r = 2` | new `D[1] = D[4]` spans the leading direction of the two matrices side by side: distance 0.0 | distance 0.15 and 0.009, at two seeds |
| `group_third_mask`: shape `(5, 5, 5)`, `sharing='aaa'`, the old slots of `D` rolled by one at mode 2 | `ValueError` | accepted. Rolled at mode 1, it is still refused |
| `fe_step_ranks_unshared`: shape `(8, 3, 8)`, `sharing='aba'`, `tucker_ranks=(3, 2, 3)`, `tt_ranks=(1, 2, 2, 1)` | `D` of ranks `(3, 2, 3)`, no warning | `(2, 2, 2)`, with a warning |
| `fe_loop_ranks_unshared`: the same, `max_passes=0` | the same | the same |

The first matters in use: the hint of a fit is the gradient of its misfit, which becomes small. In the last two, a shared factor of rank 3 is possible between bonds of 1 and 2, because the two modes together
fill it. Without sharing it is not.

What would close them: `test_definition` with one case whose coordinates are scaled by 1e-10; one sharing `'abaab'` in `test_sharing`, and the refusal with the slots of its mode 3 rolled; and the input of
the last two rows in the frontend's `test_sharing`.

### Four planted after the reading

| Fault | What is wrong | An input that shows it | Why the tests do not |
|---|---|---|---|
| `late_mode_sizes` | sharing: the mode sizes in a group are not compared | sizes 4 and 6 shared, equal masks: accepted | C1 |
| `late_frame_ranks` | the ranks of the whole frame are not checked, only those of the old block | one more real slot of `U` in the new block: accepted | C2 |
| `late_right_ranks` | the ranks of `R` are not checked | one more real slot of `R` at bond 2: accepted | C2 |
| `late_truncating_never_stops` | `alternate=False`: the pass that lowers the ranks cannot stop the loop | `tol=10`: movements `[1.25, 1.02, 0.3]` in place of `[1.25, 1.02]` | C5 |

## 2. The reading

`A` are the old vectors of a basis of the frame and `P` the new ones, `B` the old vectors of the basis across the cut, `Z` the tensor of the tangent vector as a matrix at that cut. **"A step"** means what
`assert_step` asserts: every basis is orthonormal; `A` is kept; `P1` spans the leading left singular directions of `Q Q^T (I - A A^T) Z (I - B B^T)`, or of `Q Q^T P` in a store that is not updated; the
movement is the largest `||(I - P1 P1^T) Q Q^T P||`. The marks are explained below the tables.

### Frontend

| Test | Its claim in one line | Marks |
|---|---|---|
| `Tangent.test_definition` | the result is a step, for each element of the stack; also from the zero tensor and for one mode | D1, E1, E2, G1 |
| `Tangent.test_lower_output_ranks` | with lower ranks: a step that keeps as many leading vectors as asked for | |
| `Tangent.test_update` | with `update`: a step in those stores, the others transported | |
| `Tangent.test_sharing` | `D[0] = D[2]`, from the two matrices side by side | G2, G3, G5 |
| `Tangent.test_ranks_that_no_manifold_has` | bond ranks `(1, 3, 5, 1)` give those of `(1, 3, 4, 1)`, with a warning | |
| `Tangent.test_output_ranks_of_an_old_frame_that_is_not_minimal` (xfail) | output at the old ranks: a step, with no new vector left | |
| `Tangent.test_without_masks` | `None` with every slot real gives the frame back, movement 0 | C3 |
| `Tangent.test_refuses_what_does_not_fit` | masks of another width, `d` or stack, or a stack `K`: `ValueError`, in unsafe mode | G4 |
| `Tangent.test_refuses_a_frame_that_is_not_orthonormal` (xfail) | `1.5 L`: `ValueError` in safe mode | |
| `Tangent.test_refuses_shared_modes_that_are_not_tied` (xfail) | `D[2] != D[0]`: `ValueError` in safe mode | |
| `Aligned.test_passes` | pass `k` is a step with the projection at its own frame, on the documented schedule | A1, B1, E3 |
| `Aligned.test_result` | the result is orthonormal, holds the old frame, and has the ranks, widths and leg slots stated | F1 |
| `Aligned.test_ranks_that_no_manifold_has` | the same for a target that is lowered, with a warning | |
| `Aligned.test_old_ranks_that_are_not_minimal` (xfail) | the same for an old frame whose ranks are not minimal | |
| `Aligned.test_stop` | the last pair, or the last single pass, is the first that moves less than `tol` | C5 |
| `Aligned.test_captures_a_hint_that_fits` | a hint of rank one lies in the span of every basis of the result | D2 |
| `Aligned.test_sharing` | every pass is a step with modes 0 and 2 together, and `D[0] = D[2]` | G2, G3 |
| `Aligned.test_no_passes` | `max_passes=0`: a frame as in `test_result`, another for another seed, no projection | |
| `Aligned.test_nothing_to_complete` | a target of the old ranks gives the old frame, no projection | |
| `Aligned.test_refuses_masks_that_do_not_fit` | masks of another width or `d`: `ValueError`, in unsafe mode | |
| `Aligned.test_refuses_a_frame_that_is_not_orthonormal` (xfail) | `1.5 D`: `ValueError` in safe mode | |
| `Aligned.test_refuses_shared_modes_that_are_not_tied` (xfail) | `D[2] != D[0]`: `ValueError` in safe mode | |

### Backend

| Test | Its claim in one line | Marks |
|---|---|---|
| `Step.test_definition` | as on the frontend, and the new real slots come first in their block | D1, E1, E2, G1 |
| `Step.test_lower_output_ranks` | as on the frontend, and ranks given once for a stack | |
| `Step.test_update` | as on the frontend, and an updated store may lose a vector | |
| `Step.test_sharing` | as on the frontend | G2, G5 |
| `Step.test_vector_with_nothing_new` | `Z = 0`: an orthonormal frame that holds the old one | |
| `Step.test_refusals` | ranks, `update`, split or sharing that do not fit: `ValueError` | B2, C1 |
| `Step.test_refuses_ranks_that_no_frame_of_a_t3_has` | one real slot of `U` too many: `ValueError` | B2, C2 |
| `Step.test_refuses_shared_modes_with_different_old_slots` | old slots of `D[2]` rolled: `ValueError` | C4 |
| `Step.test_limitation_boundary_legs` | a boundary leg or an output boundary rank of 2: `ValueError` | |
| `Compact.test_definition` | the same real cores, real slots first and in their order, the two boundary legs left in place | |
| `Compact.test_refuses_widths_that_do_not_hold_the_frame` | a width below a rank, or a leg slot past the width: `ValueError` | |
| `Loop.test_passes` | as on the frontend | A1, B1, E3 |
| `Loop.test_result` | as on the frontend, with old ranks that are not minimal | F1 |
| `Loop.test_stop` | as on the frontend | C5 |
| `Loop.test_captures_a_hint_that_fits` | as on the frontend | D2 |
| `Loop.test_sharing` | as on the frontend | G2 |
| `Loop.test_no_passes` | as on the frontend | |
| `Loop.test_nothing_to_complete` | as on the frontend | |
| `Loop.test_refusals` | ranks, widths, counts or coordinates that do not fit: `ValueError` | B2, C1 |
| `Loop.test_limitations` | a stack, a wide leg, a boundary rank of 2: `ValueError` | |

### The marks

**A. Several claims (1).**
- A1 (`test_passes`, 2 tests). That each pass is a step; the order of the stores; the ranks in each pass; the number of passes. The first is mathematics and the others are the schedule. It reads well as one
  test, since a pass has to know its stores and ranks to be checked.

**B. A correct implementation could fail (2).**
- B1 (`test_passes`, 2 tests). It holds the loop to the schedule pass by pass. The schedule is documented and is the meaning of the options, so I would keep it. A better schedule would fail it, as the writer says.
- B2 (3 tests). Some refusals are recognised by words of the sentence: `transport`, `level width`, `orthogonal representation`, `below|old`. The others name an argument.

**C. An input that cannot show the mistake (5).**
- C1 (2 tests). "Modes of two sizes" shares modes 0 and 2, whose old masks also differ. So the input is wrong in two respects, and the word `shar` is in both messages. `late_mode_sizes` passes for this reason.
- C2. The slot too many is in `U`, and always in the old block (the first slot that is not real). The check covers four stores in two blocks, and one of the eight is tried.
- C3. Without masks every edge has rank 1, so there is no new vector and nothing to turn. The test shows that `None` is accepted and no more. The docstring says so and its reason holds: legs of 1 force it.
- C4. The group has two modes. A check that looks at the first two modes of a group passes: `group_third_mask`.
- C5 (`test_stop`, 2 tests). The docstring says that with `alternate=False` the pass that lowers the ranks can be the one that stops the loop. In the run it moves 1.02 and `tol` is 0.1, so this is not shown.
  **The sources disagree here.** `docs/aligned_augmented_frame.md` ("The truncating pass never stops the loop") and the docstring of `fv_aligned_augmented_frame` ("the stop is tested on pairs only, never on
  the truncating pass") say the opposite of the test. The code, ragged and uniform, does what the test says.

**D. Proved in the test (2).**
- D1 (the head of both files). A step in dense matrices. The argument is in the writer's report and I think it holds. Split `Z` at the cut into the terms whose coordinate is on the near side and on the far
  side. The far terms have their rows in `[A P]`, and `I - A A^T` leaves `P`. The near terms have their columns in the far basis, and `I - B B^T` leaves its new part. `Q Q^T` then writes the rows in the new
  bases further out, as the messages do. It commutes with `I - A A^T`, because `A` is built from the old vectors further out, which stay. The two terms are the two blocks of the edge identity in section 5 of
  `docs/padded_frame_cone.tex`. Two or three of these sentences belong in the file: the head states the formula and not why it is a step.
- D2 (`test_captures_a_hint_that_fits`, 2 tests). The writer's report says that this is measured and not proved. At these sizes there is an argument. The default oversampling of 5 gives the working ranks
  `n = (4, 5, 6)`, `r = (1, 4, 6, 1)`, which are full, so the tangent space there is the whole space and `Z` is the hint itself. Then `(I - A A^T) Z (I - B B^T)` has rank one, and the pass that lowers the ranks finds its
  direction exactly. From there on every basis spans the hint, so its projection is the hint, and nothing moves. It came out so at 300 seeds, to 5e-15, and already after one pass.
  **It is not true in general**: with `oversampling=0` at shape `(6, 7, 8)`, from ranks 2 to ranks 3, the result misses a hint of rank one by up to 7e-5 after the default passes. The docstring should say what it rests on.

**E. Helpers to study (3).**
- E1. `assert_step` with `bases` and `cuts`, 53 lines. It is the definition of the function, and nine tests of the frontend file and seven of the backend file rest on it. It has to be read once with the head of the file; after that the tests are short.
  The two assertions inside it, that the directions exist and that they are unique, are what make the comparison fair.
- E2. `augmented_frame`. The lines with `is_new`, `beside` and `out` took me longest. The comment at the end of the loop says what they do. The three triples `(1, 2, 0)`, `(b | c, a | c, a | b)` and `(a, b, c)` need a
  drawing or a second line.
- E3. `projection` writes `project_ambient` a second time, in gauged coordinates. `test_passes` and `test_sharing` do not need it: they compare each pass with the tensor that `project` gave, so any tangent vector
  at the frame should do, such as `random_tangent` (not tried). `test_stop` and `test_captures_a_hint_that_fits` do need a projection.

**F. A claim made twice (1).**
- F1 (`test_result`, 2 tests). Its first case is checked again by `assert_holds` in `test_captures_a_hint_that_fits`: the same old ranks, target and options, with another hint. The other cases stand only here.

**G. A claim I expected and did not find (5).**
- G1. That the step does not depend on the size of the vector. It is a property of the definition, and the code scales the content to have it: `tiny_hint`.
- G2. Two groups, or a group of three modes. All sharing is `'aba'`: `group_short_counts_twice`, `group_third_mask`.
- G3 (frontend). Ranks that a shared manifold has and an unshared one has not: the two `_ranks_unshared`.
- G4 (frontend). Only one of `tucker_ranks` and `tt_ranks`. The frontend lowers them only when both are given, and leaves the refusal to the backend: `one_rank_ignored`.
- G5. A stack together with `sharing`, which both signatures of the step allow. I ran `check` of the backend file on it, with a stack `(2, 3)` of different ranks, at the ranks of the frame and at lower ones. It is right.

Smaller: the backend's `test_result` calls the case of `self.OLD` "minimal ranks", and the comment at `OLD_TIED` says that they are not minimal.

### Lines, without blank ones

| File | Helpers | Of these, methods of the test classes | Tests | `setUp` |
|---|---|---|---|---|
| frontend | 131 | 36 | 182 | 4 |
| backend | 136 | 40 | 240 | 6 |

Six helpers stand word for word in both files: `augmented_frame`, `old_frame`, `stacked`, `bases`, `cuts`, `assert_step`.
