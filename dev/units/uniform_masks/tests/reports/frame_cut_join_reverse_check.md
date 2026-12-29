# A check of the tests of cut, join and reverse of frames and of what stands at them

Tests: `tests/uniform/test_frame_cut_join_reverse.py` (frontend, 23) and `tests/uniform/test_backend_frame_cut_join_reverse.py` (backend, 19).

36 faults were written before the test files were opened. 34 were seen, 2 were not: a bond of rank zero that is refused (36 below), and coordinates that do not fit their frame (24). Reading the tests then showed one input that is weaker than it looks: at a join, real slots of the wide `rR` or `rL` can be lost without a test failing. Two faults made to show that passed both files.

The tests pass on the library at the seeds they have and at twelve other sets of seeds. They also pass on an allowed variant, in which the new slots of a join hold `7e3` in place of zeros and every number moves by `1e-14` of itself.

## 1. The faults

Each was planted in a copy of the package of its own, and changes a result or a refusal on a valid input (a probe of 417 calls, compared with the unchanged package).

| | Fault | What | Where | Frontend file | Backend file |
|---|---|---|---|---|---|
| 1 | `rev_U_axis_from_front` | `U` reversed along the stack as well, when `C` has two axes | `ufv_frame_reverse` | yes | yes |
| 2 | `rev_frame_one_mode` | a frame of one mode returned as it is | `ufv_frame_reverse` | yes | yes |
| 3 | `rev_coords_one_mode` | coordinates at one mode returned as they are | `ufv_coordinates_reverse` | yes | yes |
| 4 | `rev_coords_flips_stack` | `V` reversed along the stack as well | `ufv_coordinates_reverse` | yes | yes |
| 5 | `rev_masks_one_mode` | masks of one mode returned as they are | `ufv_frame_reverse_masks` | yes | yes |
| 6 | `rev_masks_from_ranks` | masks rebuilt as prefix masks from the ranks: the gaps are lost | `ufv_frame_reverse_masks` | yes | yes |
| 7 | `rev_masks_ends_not_exchanged` | the last row of the new right masks is the old `left[d]`, not `left[0]` | `ufv_frame_reverse_masks` | yes | yes |
| 8 | `rev_covector_becomes_vector` | a covector comes back as a vector | `_Coordinates.reverse` | yes | cannot (frontend code) |
| 9 | `rev_frame_shape_kept` | `shape` not reversed | `UT3FrameSupercores.reverse` | yes | cannot (frontend code) |
| 10 | `seg_masks_negative_slice` | left and right rows taken as `start : stop + 1`, wrong for negative numbers | `ufv_segment_masks` | yes | yes |
| 11 | `seg_masks_far_rows` | the rows `left[e]` and `right[0]` of the piece taken from the ends of the whole chain | `ufv_segment_masks` | yes | yes |
| 12 | `seg_last_left_core_zero` | the last `L` of a piece set to zero, since no tangent vector of the piece uses it | `ufv_segment` | yes | yes |
| 13 | `seg_stop_zero_is_none` | `stop=0` read as `None` | `_segment_sites` | yes | yes |
| 14 | `seg_empty_allowed` | the check for a piece without a mode dropped | `_segment_sites` | yes | yes |
| 15 | `seg_stop_past_end_refused` | `stop > d` refused | `_segment_sites` | yes | yes |
| 16 | `seg_vector_shape_negative_start` | `shape` of the piece wrong for a negative `start` | `_Coordinates.segment` | yes | cannot (frontend code) |
| 17 | `seg_point_shape_first_modes` | `shape` of a piece of a point is that of the first modes | `UT3BasePointSupercores.segment` | yes | cannot (frontend code) |
| 18 | `seg_frame_narrows_N` | `N` narrowed to the largest mode of the piece | `UT3FrameSupercores.segment` | yes | cannot (frontend code) |
| 19 | `seg_covector_becomes_vector` | a piece of a covector is a vector | `_Coordinates.segment` | yes | cannot (frontend code) |
| 20 | `cat_rR_of_first` | width `rR` of the first piece, not the largest | `ufv_concatenate` | yes | yes |
| 21 | `cat_nD_of_last` | width `nD` of the last piece, not the largest | `ufv_concatenate` | yes | yes |
| 22 | `cat_two_or_more` | one piece refused | `ufv_concatenate` | yes | yes |
| 23 | `cat_H_pads_left_bond_in_front` | new slots of the left bond of `H` put before the old ones | `utv_concatenate` | yes | yes |
| 24 | `cat_coords_fit_unchecked` | the check that coordinates fit their own frame dropped | `utv_concatenate` | **no** | **no** |
| 25 | `cat_V_width_of_first` | slots of `V` past the `nU` of the first piece lost | `utv_concatenate` | yes | yes |
| 26 | `cat_shape_first_mode_repeated` | each piece contributes its first mode size, repeated | `_AtFrame.concatenate` | yes | cannot (frontend code) |
| 27 | `cat_mixed_classes` | the check that the pieces are of one class dropped | `_AtFrame.concatenate` | yes | cannot (frontend code) |
| 28 | `catm_right_seam_unchecked` | right masks not compared where two pieces meet | `ufv_concatenate_masks` | yes | yes |
| 29 | `catm_left_seam_unchecked` | left masks not compared where two pieces meet | `ufv_concatenate_masks` | yes | yes |
| 30 | `catm_first_stack_element` | compared in the first stack element only | `_join_bond_masks` | yes | yes |
| 31 | `catm_first_seam_only` | compared where the first two pieces meet only | `_join_bond_masks` | yes | yes |
| 32 | `catm_ranks_not_slots` | ranks compared, not slots | `_join_bond_masks` | yes | yes |
| 33 | `catm_common_width_only` | compared on the slots that both pieces store | `ufv_concatenate_masks` | yes | yes |
| 34 | `catm_new_slots_real` | the new slots of the down masks are real | `ufv_concatenate_masks` | yes | yes |
| 35 | `catm_one_width_r` | left and right masks at one width, the larger of `rL` and `rR` | `ufv_concatenate_masks` | yes | yes |
| 36 | `catm_zero_rank_seam_refused` | a bond of rank zero, where two pieces meet, refused | `_join_bond_masks` | **no** | **no** |

"Cannot": the fault is in a frontend class, which the backend file does not test.

### Not seen

**`catm_zero_rank_seam_refused`.** A bond may have rank zero, and pieces that meet at one fit. No input of either file has an edge of rank zero: `random_frame` draws ranks of at least one.

```python
masks = ut3.UT3FrameMasks(np.ones((2, 2), bool), np.ones((2, 3), bool),
                          np.array([[1, 0], [0, 0], [1, 1]], bool),      # left bond 1 has no real slot
                          np.array([[1, 0], [1, 1], [0, 1]], bool))
ut3.UT3FrameMasks.concatenate([masks.segment(0, 1), masks.segment(1)])
# faulty: ValueError.   Right, and what the library does: the masks it was cut from
```

**`cat_coords_fit_unchecked`.** `utv_concatenate` refuses coordinates that do not fit their own frame. Without the check it pads or cuts them to fit, silently. On the frontend the classes refuse such a pair when it is made, so this is a claim for the backend file.

```python
nD, nU, rL, rR, N = 2, 3, 2, 2, 4
f = np.ones((1, nD, N)), np.ones((1, rL, nU, rR)), np.ones((1, rL, nD, rL)), np.ones((1, rR, nD, rR))
H = np.ones((1, rL, nD, rR))
utv_concatenate([(f, (np.ones((1, nU, N)), H)), (f, (np.ones((1, nU + 1, N)), H))])
# faulty: V of shape (2, 3, 4), the fourth slot of the second piece lost (with nU - 1: a slot of zeros added)
# Right, and what the library does: ValueError, "coordinates[1].V and frames[1].up_tt_supercore disagree on the padded width nU"
```

### Two more, planted after reading the tests

These are not counted above, since they were made to confirm a mark (`W`, below). In `ufv_concatenate` the widths stay the largest, and the slots past the width of one piece are set to zero:

| Fault | Frontend file | Backend file |
|---|---|---|
| slots of `R` and `U` past the `rR` of the **first** piece lost | **no** | **no** |
| slots of `R` and `U` past the `rR` of the last piece lost | yes | yes |
| slots of `L` and `U` past the `rL` of the first piece lost | yes | yes |
| slots of `L` and `U` past the `rL` of the **last** piece lost | **no** | **no** |

```python
x, _ = random_frame(rng, (4, 5), rL=3, rR=3)
y, _ = random_frame(rng, (6, 3), rL=5, rR=6)
W = ut3.UT3FrameSupercores.concatenate([x, y])
# faulty (first): W.right_tt_supercore[2:, 3:] is zero.   Right: it is y.right_tt_supercore[:, 3:]
```

## 2. The reading

Marks: **S** several claims; **C** a claim that a correct implementation could fail; **W** an input that cannot show the mistake it is there for; **P** an identity that the test proves for itself; **H** a helper that had to be studied; **T** a claim made twice.

Notation: mode `i` of a frame has cores `D_i, U_i, L_i, R_i`; what stands there adds `V_i, H_i`; `G^T` is `G` with its two bonds exchanged; `mD, mU, mL, mR` are the masks.

### Frontend

| Test | Its claim | Marks |
|---|---|---|
| `TestFrameReverse.test_definition` | `(D,U,L,R)'_i = (D, U^T, R^T, L^T)_{d-1-i}`; `N' = N` reversed; the widths `rL, rR` exchanged | |
| `TestFrameSegment.test_definition` | core `i` of `segment(a, b)` is core `a + i`; widths unchanged; `a, b` as in a Python slice | |
| `TestFrameSegment.test_refuses_a_piece_without_a_mode` | an empty slice raises | |
| `TestFrameConcatenate.test_definition` | the cores are those of `x`, then `y`, then `z`, at the largest widths | W, H |
| `TestFrameConcatenate.test_one_piece` | `concatenate([x]) = x` | |
| `TestFrameConcatenate.test_refuses_what_does_not_fit` | no piece, `C = ()` with `C = (2,)`, and masks among the pieces raise | S |
| `TestMasksReverse.test_definition` | `mD'_i = mD_{d-1-i}`, `mU'_i = mU_{d-1-i}`, `mL'_i = mR_{d-i}`, `mR'_i = mL_{d-i}` | |
| `TestMasksSegment.test_definition` | `mD, mU` at `a..b-1`, `mL, mR` at `a..b` | |
| `TestMasksSegment.test_refuses_a_piece_without_a_mode` | an empty slice raises | |
| `TestMasksConcatenate.test_definition` | the rows of the pieces in order, a shared bond once, new slots not real | H |
| `TestMasksConcatenate.test_one_piece` | `concatenate([m]) = m` | |
| `TestMasksConcatenate.test_refuses_bonds_with_different_real_slots` | the join raises unless `mL` and `mR` agree slot by slot on both sides of each bond where pieces meet, in every stack element | C |
| `TestMasksConcatenate.test_refuses_what_does_not_fit` | no piece, two stacks, and a frame among the pieces raise | S |
| `TestAtAFrameReverse.test_definition` | `V'_i = V_{d-1-i}`, `H'_i = H^T_{d-1-i}`, at the reversed frame; class and stack kept | H |
| `TestAtAFrameReverse.test_tensor` | the tensor of `v.reverse()` is the transpose of the tensor of `v` | P, T |
| `TestAtAFrameSegment.test_definition` | the six cores `a + i`; class and stack kept | |
| `TestAtAFrameSegment.test_tensor` | `v = a R_b + L_a b` for the two pieces `a, b` of `v` | P, T |
| `TestAtAFrameSegment.test_refuses_a_piece_without_a_mode` | an empty slice raises, for each class | |
| `TestAtAFrameConcatenate.test_definition` | the six lists of cores of `x`, then `y`, then `z`; class and stack kept | W |
| `TestAtAFrameConcatenate.test_tensor` | the join of `x, y, z` is `x R_y R_z + L_x y R_z + L_x L_y z` | W, P, T |
| `TestAtAFrameConcatenate.test_one_piece` | `concatenate([p]) = p` | |
| `TestAtAFrameConcatenate.test_refuses_what_does_not_fit` | no piece, a piece of another class, and two stacks `C` raise | S |
| `TestAtAFrameConcatenate.test_refuses_two_stacks_of_vectors` | pieces must agree in `K` and in `C`, and agreeing in `K + C` is not enough | |

### Backend

| Test | Its claim | Marks |
|---|---|---|
| `TestUfvFrameReverse.test_definition` | as `TestFrameReverse` | |
| `TestUfvCoordinatesReverse.test_definition` | `V'_i = V_{d-1-i}`, `H'_i = H^T_{d-1-i}` at the real slots | H |
| `TestUfvSegment.test_definition` | core `a + i`; widths unchanged | |
| `TestUfvSegment.test_refuses_a_piece_without_a_mode` | an empty slice raises | |
| `TestUfvConcatenate.test_definition` | the cores of `x`, then `y`, then `z`, at the largest widths | W, H |
| `TestUfvConcatenate.test_one_piece` | the join of one piece is that piece | |
| `TestUfvConcatenate.test_refuses_what_does_not_fit` | no piece, and two stacks, raise | S |
| `TestUtvSegment.test_definition` | the frame's cores, `V` and `H` at `a + i` | |
| `TestUtvSegment.test_refuses_a_piece_without_a_mode` | an empty slice raises | |
| `TestUtvConcatenate.test_definition` | the frames joined, and `V`, `H` of the pieces in order | W |
| `TestUtvConcatenate.test_one_piece` | the join of one piece is that piece | |
| `TestUtvConcatenate.test_refuses_what_does_not_fit` | no piece raises; pieces must agree in `K` and in `C` | S |
| `TestUfvFrameReverseMasks.test_definition` | as `TestMasksReverse` | |
| `TestUfvSegmentMasks.test_definition` | `mD, mU` at `a..b-1`, `mL, mR` at `a..b` | |
| `TestUfvSegmentMasks.test_refuses_a_piece_without_a_mode` | an empty slice raises | |
| `TestUfvConcatenateMasks.test_definition` | the rows in order, a shared bond once, new slots not real | H |
| `TestUfvConcatenateMasks.test_one_piece` | the join of one piece is that piece | |
| `TestUfvConcatenateMasks.test_refuses_bonds_with_different_real_slots` | as on the frontend | C |
| `TestUfvConcatenateMasks.test_refuses_what_does_not_fit` | no piece, and two stacks, raise | S |

### The marks

**W, 5 tests, one cause.** `fitting_pieces` gives the largest `rL` and `rR` to the piece in the middle. That piece has one mode, so both its bonds are shared, and their real slots are copied from its neighbours. Its extra slots are therefore never real. Among the outer pieces, the last (`rR = 4`) has fewer right slots than the first (`rR = 5`), and the first (`rL = 4`) fewer left slots than the last (`rL = 5`). So no piece has a real right slot past the width of the first, or a real left slot past the width of the last: 0 of 200 seeds, against 200 of 200 for the opposite pairs. A join that loses those slots passes; only a wrong width is seen. Exchanging `rR` between `x` and `z` moves the gap and does not close it. A middle piece of two modes, with a bond of its own, would close it.

**C, 2 tests.** The two tests `test_refuses_bonds_with_different_real_slots` expect the message to match `bond %d.*left` (or `right`), so they fix that it gives the bond's number, and gives it before the side. A correct refusal that says "the left masks of pieces 0 and 1 differ" fails. It is mild: the pattern is also what shows that the refusal is about the bond that was changed. The other patterns ask for the function or the argument by name.

**P, 3 tests.** All three arguments hold.
- Join: the tensor of a vector is a sum over the mode that is varied, with left cores before it and right cores after it. Grouping the terms by the piece that holds the varied mode gives the three products. The bonds between pieces are summed over the same real slots on both sides, which `fitting_pieces` ensures.
- Cut: the same with two pieces.
- Reverse: transposing a chain reverses its cores and exchanges their bonds. The left cores then stand after the varied mode, which is where right cores belong. The legs are open over their real slots, whose order does not change.

**T, 3 tests.** The three `test_tensor` follow from the `test_definition` beside them, by the arguments above. None of the 36 faults was seen by a `test_tensor` alone. They are the only place that says what the operations mean for a vector, and they cost about 0.03 s each, so this is a remark and not advice to remove them. The three `test_definition` at a frame also compare `D, U, L, R` again; that is needed, since each method builds its frame itself (fault 17, `seg_point_shape_first_modes`, was seen only there).

**S, 6 tests.** Each `test_refuses_what_does_not_fit` holds two or three refusals that have nothing in common but that they refuse. The docstrings say so, and each has a pattern of its own.

**H, 6.** `fitting_pieces` and `joined_masks`, in each file: which widths are largest, which bond rows are copied, and why the numbers 5, 6 and 7 are written out in `joined_masks`. Also `cores_at` (frontend), which makes a vector of a point to read its centers, and `assert_same_coordinates` (backend), which finds `K` by counting the axes of the masks.

**Expected and not found, 4.**
1. An edge of rank zero, in any of the operations: fault 36.
2. `utv_concatenate` refuses coordinates that do not fit their frame: fault 24.
3. A stack `K` with two axes. `C = (2, 3)` has two, and `K = (4,)` has one.
4. "Orthonormal frame if frame", which the signatures of `reverse` and `segment` state. It follows from the definitions, and it held when tried. It also held for a join of the pieces of an orthonormal frame, which the signature of `ufv_concatenate` does not state.

### Lines

Lines that are not blank, by function and class.

| File | Helpers | Tests |
|---|---|---|
| frontend | 47 (11 functions) | 249 |
| backend | 53 (10 functions) | 174 |

Seven of the helpers have the same name in both files (`assert_same_masks`, `turned`, `reversed_masks`, `piece_masks`, `padded`, `fitting_pieces`, `joined_masks`) and do nearly the same there (on tuples of arrays in place of the classes).
