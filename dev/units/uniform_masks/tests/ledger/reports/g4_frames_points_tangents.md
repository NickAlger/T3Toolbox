# Ledger, group g4: frames, base points, tangents and covectors

**In short.** Of 226 claims in the older tests of these objects, 181 are held in full by tests that stay. Nine need a new test, all small. Eighteen are tests of something else, or tests on raw arrays, that only have to be moved off the old classes. Fifteen can go. One question is for you: the frame weights.

Before the old modules go, `tests/_properties.py` has to be rewritten. The CI run that checks signatures uses it, also for the new package, and it builds old classes inside (last section but one).

## Counts

The 11 files define 294 tests. 196 tests touch the uniform layer and have a row or more. A test written once for both layers counts here as its uniform run.

| | held | partly | not held | all |
|---|---|---|---|---|
| `uniform` | 176 | 7 | 6 | 189 |
| `vehicle` | 5 | 5 | 16 | 26 |
| `old-class` | - | - | 11 | 11 |
| all | 181 | 12 | 33 | 226 |

| proposal | rows | |
|---|---|---|
| none | 183 | 177 are held; 6 are not in `tests/uniform`, but their own test names no old class and stays |
| carry | 9 | |
| convert | 18 | 4 of them are held already, and only make their inputs through an old class |
| drop | 15 | 11 are about an old class; 4 are explained below |
| ask | 1 | |

208 rows are marked sure, 17 likely, 1 unsure. "I ran it" below means a few lines on the new package, in `scratch/`; I ran no test file.

## What waits for a decision

### Carry: true of the new package, and not held, or not in full, in `tests/uniform`

| # | Claim | From | Proposal |
|---|---|---|---|
| 1 | A member of the manifold geometry, given a ragged object where a uniform one belongs, or the reverse, raises `TypeError` in safe and unsafe mode | `test_uniform_base_point_cotangent.py`, `TestOneLayerPerCall::test_manifold` | One table of refusals for 1, 2 and 3. The new tests try the other uniform classes and bare arrays, never a ragged object. I ran 25 calls in both directions, in both modes, and all refuse. The old error named the conversion to call; the new one names only the two classes |
| 2 | The same for the shared manifold | same class, `test_shared` | the same table |
| 3 | `concatenate` refuses a ragged piece among uniform ones, or the reverse | `test_boundary_rule_frames.py`, `TestJoinTakesOneLayer` | the same table |
| 4 | The shared `randn` refuses a companion (`shared_data=`) made by the ragged layer | `TestOneLayerPerCall::test_a_companion_of_the_other_layer` | One more case in `test_random_draws.py`. The five other members have it. I ran it: refused |
| 5 | The same T3 gives the same frame each time, also where the frame has directions to spare, which are a choice | `test_uniform_tangent_vectors.py`, `TestPadSafeFrame::test_deterministic` | `test_base_point.py`: two calls at cores of rank one agree to rounding. The older test asks for equal bits. If two calls gave two frames, vectors made at them would be refused as standing at different frames |
| 6 | The point of a T3 whose tensor cancels, `x - x` with cores of size one, has consistent centers, relative to the tiny norm that rounding leaves | `test_tangent_vectors.py`, `test_is_consistent_at_any_scale` | `test_base_point.py`: one more T3 in the list. True for 300 of 300 random `x`. I know of no written argument for it, so the test should give one or call it an observation |
| 7 | A single piece whose own four arrays, or own four masks, do not fit together is refused by the backend's joins | `test_frame_edge_cases.py`, `test_the_pieces_of_a_uniform_frame_are_frames` | `test_backend_frame_cut_join_reverse.py`: one case for the arrays and one for the masks. I ran both: refused |
| 8 | The T3 of an orthonormal point is left-orthogonal, and has minimal ranks where the frame has | `test_properties_of_frames_and_tangents.py`, `test_base_points` | `test_base_point.py`: one test for the first. The second is held in `tests/test_ut3.py` (`TestPropertiesKept`), which would have to move if that file goes. The signature run of CI asks for both |
| 9 | Widths given to `from_t3frame` by position mean `(N, nD, nU, rL, rR)` | `test_uniform_tangent_vectors.py`, `TestUT3Frame::test_stores_are_named_by_side` | `test_frame_ragged_conversions.py`: one call by position. All new calls use keywords. The least important of the nine |

### Convert: the same test with the new objects

| # | Claim | From | Proposal |
|---|---|---|---|
| 10 | Flattened by jax and rebuilt, a frame is the same frame: four arrays, its mode sizes in a static part with a hash | `test_uniform_tangent_vectors.py`, `TestUT3Frame::test_pytree_roundtrip` | A table with a row for each of the four new classes. I ran it for all four, and it holds. See "Frames under jax" |
| 11 | The same for a vector: six arrays | `TestUT3Tangent::test_pytree_roundtrip` | the same table |
| 12 | `local_model`, `newton_cg` and `gradient_descent` refuse a uniform start with wide legs, name the way out, and take the squashed start | `test_boundary_rule_frames.py`, `TestTheOptimizersRefuseWideLegs` | The new package has this for `local_model` only (`tests/test_ut3_fitting.py`). I ran all three: they do |
| 13 | `local_model` refuses a wide start also when its base point is given | same class | the same |
| 14 | A fit reads the point from its centers: junk in `L[d-1]` and `R[0]` changes nothing in the local model, the retraction, the regularizer and the optimizers | `backend/test_optimization_point_from_centers.py`, first test | No counterpart. The old class only packs the start and makes tensors dense. The helper `tests/_fits.py` takes an old object too |
| 15 | The same for the augmented starts, and Newton from them | same file, second test | As above, and compare to a tolerance: it asks for equal bits after two Newton steps |
| 16 | The stated property "prefix masks" is refused after a direct sum, and taken under a flag that is false | `test_properties.py`, `test_prefix_masks` | The same on `ut3.UT3Masks`. The new signatures state this property dozens of times |
| 17 | "Prefix masks" asks nothing of the two boundary legs, of a T3 and of a frame | `test_prefix_masks_leave_the_legs_out` | The same table on `UT3Masks` and `UT3FrameMasks` |
| 18 | The stated property "squashed", for objects and for stacks | `test_squashed` | The test on bare masks in that file has neither masks objects nor a stack: add both |
| 19 | The stated property "minimal ranks" of a stack in which one element is not minimal | `test_minimal_ranks_are_those_of_the_rank_functions` | The test on masks alone has no stack: add one |
| 20 | Two arguments at one frame share its sizes; one at another frame has its own | `test_the_letters_of_another_frame` | Replace the two class names |
| 21 | What a `Spec` beside a union of classes is read as | `TestTheLanguage::test_what_is_read` | Replace one class name |
| 22 | The matcher reads a signature the same with and without stated properties | `TestTheLanguage`, `test_the_matcher_reads_what_it_would_without_them` | Replace one class name |
| 23 | A numerical property is asked of the slots that `real=` names | `test_a_property_is_about_the_slots_that_real_names` | The old class only makes the input |
| 24 | The numerical checker compares two frames through the masks that the signature names | `TestTheChecker::test_masks_in_another_argument` | On the new classes already; the old ones only make the inputs |
| 25 | `x + v` is right for a stack of vectors as long as the chain has modes | `test_point_from_centers.py`, `test_k_equals_d` | Held in `tests/uniform`. Rewrite one of its three routes, or leave it out; then the file names no old class |
| 26 | The point that the library makes is consistent, over kinds of stack and padding | `backend/test_frame_consistency.py`, `TestUniformTwins` | Held. The old class only makes the inputs: convert or drop |
| 27 | A wrong number at a real slot fails its own element of the stack alone | same class | Held; as above |

### Ask

| # | Claim | From | The question |
|---|---|---|---|
| 28 | What the signatures say of the uniform frame weights (reciprocal, square root, from singular values) holds | `test_properties_of_frames_and_tangents.py`, `test_base_points` | The weights in `experimental/` are written for the old classes, and a version for the new ones was put off as a decision of its own. This part goes with that decision. Group g9 has the rest of the weights |

### Drop, where the reason is not simply that the class goes

| Claim | Why |
|---|---|
| Pieces gauged one by one join to a vector that is not gauged; pieces of two points join to centers of no point (two rows) | True, and no wrong function would be caught by them: they follow from definitions that are held. They fit the page on cutting and joining better than a test |
| `randn(entrywise=True)` is numpy's draw of the same seed, entry for entry | One of many right draws. Its law is held |
| Unstacked vectors hold the very same frame object | About memory. Left out on purpose (row 77) |

Among the 11 old-class rows, two are checks that the new design gave up knowingly: vectors at two frames of equal widths and other masks are no longer noticed (rows from two files), since a vector holds no masks.

## Files that can stay

These work on raw arrays and name no old class, or nearly none. I propose to keep them, whatever `tests/uniform` holds.

| File | What has to change |
|---|---|
| `tests/test_sampling_point_from_centers.py` | Nothing. Four of its six uniform tests hold what `tests/uniform` does not: every variable of the sampling engine, rather than the public functions |
| `tests/test_point_from_centers.py` | row 25 |
| `tests/backend/test_frame_consistency.py` | rows 26 and 27 |

`test_properties.py`, `test_frame_edge_cases.py`, `test_boundary_rule_frames.py` and `test_tangent_vectors.py` stay for their ragged halves.

## Frames under jax (row 71 of `findings.md`)

The older file has three such tests. The new classes have no test of the round trip itself.

| Older test | New classes |
|---|---|
| flatten and rebuild a frame | None directly. `tests/test_ut3_traced_masks.py` passes frames, points, vectors and covectors through `jax.jit` and compares the numbers, which shows that they flatten and rebuild, and not what is a leaf |
| flatten and rebuild a tangent | As above. `tests/test_ut3.py::TestJax::test_jit_of_a_tangent` also maps over a vector's arrays |
| `jit` of a function of a frame | Held by `tests/test_ut3_traced_masks.py` |

Both files are outside `tests/uniform` and older than it, so they have to stay, or their jax tests need a home.

## The notes "for the ledger" that concern these files

| Row | Note | What I found |
|---|---|---|
| 71 | frame classes as pytrees | Confirmed: rows 10 and 11 |
| 77 | shared frame objects after unstacking | Confirmed: left out on purpose, proposed as drop |
| 77 | a vector cut in two is `a R_b + L_a b` | Answered: held in `test_frame_cut_join_reverse.py`, and in an older test too, so it does not stand in the new tests only |
| 77 | `TypeError` for traced masks in the converters | In none of my files. Held for two of the converters in `tests/test_ut3_traced_masks.py` |
| 82 | no backend function calls a checker | Confirmed: held by the older test alone. Its file need not go |
| 82 | one center times 1.5 gives the residual `0.5 abs(x)` | Answered: held in the new tests, and in two older ones |
| 82 | the option `already_left_orthogonal` | In none of my files |

Rows 34, 44, 51, 61, 87, 93, 100 and 101 name nothing that is in these files.

## Older tests, and other things, that look wrong in themselves

- **`tests/_properties.py` builds old classes** to ask for a property, and the signature run of CI uses it for the new package too. It has to be rewritten before the old modules go. `tests/_fits.py` and `tests/_derivative_data.py` also use old classes.
- **An error names a method that is not there.** `T3Frame.concatenate`, given a new uniform frame, advises `frame.to_t3frame()`. The new way is `ut3.to_t3frame(frame, masks)`. The errors for points and vectors are written the same way. The ragged geometry's errors still say "a T3Tangent or a UT3Tangent".
- `test_properties_of_frames_and_tangents.py`: three tests loop over closed and open legs and never use the loop variable. Each does the same work twice.
- `test_uniform_tangent_vectors.py`: `unittest.main()` stands in the middle of the file, so running it as a script skips the last four classes. Under pytest all run.
- Equal bits are asked for in `TestPadSafeFrame::test_deterministic`, the junk tests of `test_point_from_centers.py` and `test_frame_consistency.py`, and both tests of `test_optimization_point_from_centers.py`.

## What I did not read in full

- `tests/test_tangent_vectors.py` (52 tests): I searched it for every uniform name and read the one test that has any. The other 51 I take to be ragged from that search.
- All files of the list are done. Of the new tests I read each one that the ledger names. In `test_alignment.py`, `test_random_draws.py`, the two files of tangent sampling and some backend twins I read those tests and their helpers, and not the whole file.
