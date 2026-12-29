# Cut, join and reverse of frames and of what stands at them

`tests/uniform/test_frame_cut_join_reverse.py` (23 tests) and `tests/uniform/test_backend_frame_cut_join_reverse.py` (20 tests). Together about 4 s. They also pass at six other seeds, and the signature check mode (`T3TOOLBOX_TYPE_TEST_MODE`) has no finding.

**How they test.** A frame is a list of modes with four cores each, and coordinates or centers add two. The three operations are stated on those cores, without their padding: turned round, sliced, or put one after the other. This fixes everything the functions compute, and it is the only statement that covers the last left core and the first right core, which stand in no network, and points and covectors, which have no tensor here. For vectors the frontend file also states each operation on the dense tensor with open legs.

## Findings about the library

No function gives a wrong result. Two small things:

1. **The trailing comment of `ufv_coordinates_reverse` describes ragged ranks.** It says `mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]`. Here the widths are single numbers, so it should read `mD = nD, mU = nU, sL = rR, sR = rL`, as at `UT3FrameSupercores.reverse`. What it says is true of the masks `mmD[i] = mnD[d-1-i]`, and so on.
2. **The backend's two joins treat widths differently.** `ufv_concatenate` and `utv_concatenate` pad pieces of different widths to the largest. `ut3_concatenate` refuses them, with the reason that every slot is real there, and sends the caller to `ut3_widened`. Each does what its docstring says, and the tests follow that. The reason given for a T3 would hold for a frame as well.

## Results that stand only in the tests

Both follow from the definition of a tangent vector's tensor as a sum over the mode that is varied. Legs are open, and `L_a`, `R_a` are the left and right chains of piece `a`.

- Cut in two (`TestAtAFrameSegment.test_tensor`): `v = a R_b + L_a b`. The varied mode lies in `a` or in `b`. If in `a`, every core of `b` is a right core; if in `b`, every core of `a` is a left core.
- Three pieces joined (`TestAtAFrameConcatenate.test_tensor`): `x R_y R_z + L_x y R_z + L_x L_y z`, by the same argument.

## What the older tests check that these do not

| Older test | Left out | Why |
|---|---|---|
| `TestReverse`, base point | the reversed point is consistent and its frame orthonormal | both follow from the cores, which are compared exactly as real blocks |
| `TestReverse`, `TestReverseAndDtype` | reversing twice is the identity | follows from the definition |
| `TestReverse` | reversing commutes with the conversion to ragged | the uniform layer is defined on its own |
| `TestCutting.test_a_seam_of_frames` | the pieces of one frame join to it | follows from the definitions of the cut and of the join; also the example of `segment` |
| `TestCutting.test_a_seam_of_frames` | masks with fewer slots, or with none in common; the wording and the slots in the message | "one more slot" is tried with the changed piece first and with it second, which covers fewer; the message is held to the bond and to left or right |
| `TestCutting.test_a_seam_of_frames` | joining a point or a vector with a misfitting seam raises | the arrays no longer hold masks; the masks' own join refuses it |
| `TestCutting`, the rest | | about a T3 |
| `TestTheChainOfATangent` | | the chain of a tangent, another family |
| `TestFramesAndPoints` | | has nothing on these functions |

`copy`, the jax round trip and the random frames in those classes belong to other families.

## The fault script

All faults seen, all allowed changes green, no line to answer. `junk` had nothing to change anywhere, because no function returns arrays next to their masks. Where the script has no fault to plant (the reverses and the joins, whose arguments have no default) only `nudge` was tried.

| Function | Faults, wanted red | `nudge`, wanted green |
|---|---|---|
| `UT3FrameSupercores.reverse`, `UT3BasePointSupercores.reverse`, `_Coordinates.reverse` | none to plant | green |
| `UT3FrameSupercores.segment`, `UT3BasePointSupercores.segment`, `_Coordinates.segment` | `ignore:start` red, `ignore:stop` red | green |
| `UT3FrameSupercores.concatenate`, `_AtFrame.concatenate` | none to plant | green |
| `UT3FrameMasks.reverse`, `UT3FrameMasks.concatenate` | none to plant | nothing to change |
| `UT3FrameMasks.segment` | `ignore:start` red, `ignore:stop` red | nothing to change |
| `ufv_frame_reverse`, `ufv_coordinates_reverse`, `ufv_concatenate`, `utv_concatenate` | none to plant | green |
| `ufv_segment`, `utv_segment` | `ignore:start` red, `ignore:stop` red | green |
| `ufv_frame_reverse_masks` | `forget:frame_masks` red | nothing to change |
| `ufv_segment_masks` | `forget:frame_masks` red, `ignore:start` red, `ignore:stop` red | nothing to change |
| `ufv_concatenate_masks` | none to plant | nothing to change |

Since the joins and reverses got no fault from the script, nine were planted by hand, and each turned at least one test red in both files: left and right not exchanged in a reversed frame; `V` not reversed; the reversed left and right masks in the old order; the right masks of a piece one bond late; padding put in front; the coordinates of the pieces joined in the wrong order; and at a seam, only the number of slots compared, only the first stack element compared, or the right bond not checked.

## The tools and the reference module

- **`tools/planted_faults.py` does not find an inherited method.** `...UT3TangentSupercores.reverse` prints `unchanged green` and then ends in `KeyError: 'reverse'`, because `_resolve` looks in `vars(owner)`. It is the same for `segment` of vectors and covectors, and for `concatenate` of all three classes at a frame. The target has to be the class that defines the method, `_Coordinates` or `_AtFrame`, which is what the table shows.
- **`random_frame` could not draw frames that fit end to end.** It now takes `masks=`, and `fitting_pieces` uses it.

## After the reader's check

The check is `frame_cut_join_reverse_check.md`. The fault script was run again on every function: the table above holds unchanged, with 16 faults seen and all allowed changes green. The nine faults planted by hand are still seen in both files. The faults the check found unseen are now seen: in both files, except fault 24, which only the backend file can show. The tests pass at six other seeds, and the signature check mode has no finding.

### Changed

| Item of the check | Change |
|---|---|
| W: slots past the `rR` of the first piece or the `rL` of the last could be lost | `fitting_pieces` is new. It draws the masks of the whole chain and gives each piece its rows of them. The middle piece is the widest on every edge and has two modes, so it has a bond of its own; the last slot is real on every edge it does not share. Slots lost past any of `nD, nU, rL, rR`, of the first piece or of the last, now turn tests red in both files. All pieces have the full junk |
| Fault 36: a bond of rank zero refused | a third set of pieces, whose left bond 1 has no real slot, in all the joins of arrays and of masks. Seen in both files |
| Fault 24: coordinates that do not fit their frame | a new backend test, `TestUtvConcatenate.test_refuses_coordinates_that_do_not_fit_their_frame`: one entry too many on each axis of `V` and of `H` in turn, the mode axis included. Seen |
| C: the pattern fixed the bond's number and its place before the side | the pattern is now the side alone, `left` or `right`: which of the two bonds does not fit |
| H: `joined_masks`, `cores_at`, `assert_same_coordinates` | `joined_masks` and its numbers are gone, since the masks of the whole are where the pieces come from. `cores_at` reads points with the reference module. `assert_same_coordinates` is gone; the backend file compares core by core, as the frontend file does |
| A stack `K` with two axes | `K = (4, 2)` at `C = (2, 3)` |

### Not taken

| Item | Why |
|---|---|
| S: several refusals in one `test_refuses_what_does_not_fit` | they are one claim, that pieces which do not fit are refused, and each has its own pattern. Six tests would become about fifteen |
| T, P: the three `test_tensor` | kept, as the reader also leans: they are the only place that says what the operations mean for a vector, and the reader confirms the three arguments |
| "Orthonormal frame if frame" | follows from the cores, which are compared exactly. That `ufv_concatenate` does not state it for a join is a possible addition to its signature |
| An edge of rank zero in `reverse` and `segment` | they reorder and slice rows whatever the rows hold; only the join looks at the slots |
| Helpers of one name in both files | each file is read on its own, and the other families do the same. The shared part would belong in the reference module |
