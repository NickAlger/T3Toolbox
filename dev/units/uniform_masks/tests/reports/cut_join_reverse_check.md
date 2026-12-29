# Cutting, joining and reversing a uniform T3: a check of the tests

Forty faults were planted, all written down before the test files were opened. **Four were seen by neither file.** The 30 tests are green on the library as it is, also at 100 other seeds. No fault of the library was found; one error message does not name its function (mark B1).

## 1. The faults

Each is one copy of the package with a small edit, and each changes a result or a refusal on a valid input. The last two columns are the tests that failed, without the `test_` of their names. "Frontend only" and "not called" mean that the backend functions of this family never reach the faulty line.

| | Fault | File | Seen by the frontend file | Seen by the backend file |
|---|---|---|---|---|
| r1 | ut3_reverse: the bonds of a core are not exchanged when the stack has two axes | `ut3_operations.py` | `TestSupercoresReverse.definition` | `TestUt3Reverse.definition` |
| r2 | ut3_reverse: a chain of one mode is returned as it is | `ut3_operations.py` | `TestSupercoresReverse.definition` | `TestUt3Reverse.definition` |
| r3 | ut3_reverse_masks: masks of one mode are returned as they are | `ut3_masking.py` | **no** | **no** |
| r4 | ut3_reverse_masks: the interior bonds are reversed, the two leg masks stay where they are | `ut3_masking.py` | `TestMasksReverse.definition` | `TestUt3ReverseMasks.definition` |
| r5 | UT3Supercores.reverse: the shape is not reversed | `tucker_tensor_train.py` | `TestSupercoresReverse.definition`, `TestSupercoresReverse.orthogonality` | no (frontend only) |
| r6 | ut3_reverse: the TT supercore comes back in double precision | `ut3_operations.py` | `TestSupercoresReverse.definition` | `TestUt3Reverse.definition` |
| r7 | ut3_reverse_masks: bond masks are made prefixes of the same ranks | `ut3_masking.py` | `TestMasksReverse.definition` | `TestUt3ReverseMasks.definition` |
| r8 | ut3_reverse and ut3_reverse_masks: the slots of every bond in the opposite order too. The tensor closed with ones is right; the legs are not mr[d-i] | `ut3_operations.py`, `ut3_masking.py` | `TestMasksReverse.definition`, `TestSupercoresReverse.definition`, `TestSupercoresReverse.orthogonality` | `TestUt3ReverseMasks.definition`, `TestUt3Reverse.definition`, `TestUt3Reverse.orthogonality` |
| r9 | ut3_reverse: the result is right, the caller's TT supercore is overwritten | `ut3_operations.py` | `TestSupercoresReverse.definition` | `TestUt3Reverse.definition` |
| r10 | ut3_reverse_masks: with a two-axis stack the Tucker masks are also reversed over its first axis | `ut3_masking.py` | `TestMasksReverse.definition` | `TestUt3ReverseMasks.definition` |
| s1 | _segment_sites: a negative start is taken as 0 | `ut3_masking.py` | `TestMasksSegment.definition`, `TestSupercoresSegment.definition` | `TestUt3SegmentMasks.definition`, `TestUt3Segment.definition` |
| s2 | ut3_segment_masks: the bonds are cut at stop + 1 as given, wrong for a negative stop | `ut3_masking.py` | `TestMasksSegment.definition` | `TestUt3SegmentMasks.definition` |
| s3 | ut3_segment_masks: the right leg gets the mask of the right leg of the whole chain | `ut3_masking.py` | `TestMasksSegment.definition` | `TestUt3SegmentMasks.definition` |
| s4 | _segment_sites: a piece without a site is not refused | `ut3_masking.py` | `TestMasksSegment.refuses_a_piece_without_a_site`, `TestSupercoresSegment.refuses_a_piece_without_a_site` | `TestUt3SegmentMasks.refuses_a_piece_without_a_site`, `TestUt3Segment.refuses_a_piece_without_a_site` |
| s5 | _segment_sites: a piece of one site is refused | `ut3_masking.py` | `TestMasksSegment.definition`, `TestSupercoresSegment.definition`, `TestSupercoresSegment.orthogonality` | `TestUt3SegmentMasks.definition`, `TestUt3Segment.definition`, `TestUt3Segment.orthogonality` |
| s6 | _segment_sites: stop > d is refused, where Python's rules clip it | `ut3_masking.py` | `TestMasksSegment.definition`, `TestSupercoresSegment.definition` | `TestUt3SegmentMasks.definition`, `TestUt3Segment.definition` |
| s7 | ut3_segment_masks: the masks of the two legs are made prefixes of the same ranks | `ut3_masking.py` | `TestMasksSegment.definition` | `TestUt3SegmentMasks.definition` |
| s8 | ut3_segment_masks: the right leg has one mask for all elements of the stack, the union | `ut3_masking.py` | `TestMasksSegment.definition` | `TestUt3SegmentMasks.definition` |
| s9 | ut3_segment: the leg cut on the right keeps its first slot only | `ut3_operations.py` | `TestSupercoresSegment.definition`, `TestSupercoresSegment.orthogonality` | `TestUt3Segment.definition`, `TestUt3Segment.orthogonality` |
| s10 | UT3Supercores.segment: for a negative start the first mode sizes are taken | `tucker_tensor_train.py` | `TestSupercoresSegment.definition` | no (frontend only) |
| c1 | _join_bond_masks: only the first seam is checked | `ut3_masking.py` | `TestMasksConcatenate.refuses_legs_with_different_real_slots` | `TestUt3ConcatenateMasks.refuses_legs_with_different_real_slots` |
| c2 | _join_bond_masks: a seam is checked for the first element of the stack only | `ut3_masking.py` | `TestMasksConcatenate.refuses_legs_with_different_real_slots` | `TestUt3ConcatenateMasks.refuses_legs_with_different_real_slots` |
| c3 | _join_bond_masks: equal numbers of real slots at a seam are enough | `ut3_masking.py` | `TestMasksConcatenate.refuses_legs_with_different_real_slots` | `TestUt3ConcatenateMasks.refuses_legs_with_different_real_slots` |
| c4 | _join_bond_masks: the unions over the stack are compared | `ut3_masking.py` | `TestMasksConcatenate.refuses_legs_with_different_real_slots` | `TestUt3ConcatenateMasks.refuses_legs_with_different_real_slots` |
| c5 | _join_bond_masks: a seam of rank zero is refused | `ut3_masking.py` | **no** | **no** |
| c6 | UT3Masks.concatenate: the widths of the last piece, not the largest | `masks.py` | `TestMasksConcatenate.definition`, `TestMasksConcatenate.refuses_legs_with_different_real_slots` | no (frontend only) |
| c7 | UT3Supercores.concatenate: the widths of the last piece, not the largest | `tucker_tensor_train.py` | `TestSupercoresConcatenate.definition` | no (frontend only) |
| c8 | both frontend concatenates: n and r both become max(n, r). The tensor is right, the widths are not the largest of the pieces | `tucker_tensor_train.py`, `masks.py` | `TestMasksConcatenate.definition`, `TestMasksConcatenate.one_piece`, `TestSupercoresConcatenate.definition`, `TestSupercoresConcatenate.one_piece` | no (frontend only) |
| c9 | _widen_modes: the new mode slots come first | `ut3_operations.py` | `TestSupercoresConcatenate.definition` | no (not called) |
| c10 | ut3_widened: the new slots of the left bond come first | `ut3_operations.py` | `TestSupercoresConcatenate.definition` | no (not called) |
| c11 | UT3Supercores.concatenate: the shape is that of the first piece and the last | `tucker_tensor_train.py` | `TestSupercoresConcatenate.definition`, `TestSupercoresConcatenate.one_piece` | no (frontend only) |
| c12 | ut3_concatenate: a single piece is refused | `ut3_operations.py` | `TestSupercoresConcatenate.one_piece` | `TestUt3Concatenate.one_piece` |
| c13 | ut3_concatenate_masks: a single piece is refused | `ut3_masking.py` | `TestMasksConcatenate.one_piece` | `TestUt3ConcatenateMasks.one_piece` |
| c14 | ut3_widened: a piece that is widened comes back in double precision | `ut3_operations.py` | `TestSupercoresConcatenate.definition` | no (not called) |
| c15 | ut3_concatenate: the result has the precision of the first piece | `ut3_operations.py` | **no** | **no** |
| c16 | ut3_concatenate: stacks that differ are broadcast, not refused | `ut3_operations.py` | `TestSupercoresConcatenate.refuses_what_does_not_fit` | `TestUt3Concatenate.refuses_what_does_not_fit` |
| c17 | ut3_concatenate_masks: stacks that differ are broadcast, not refused | `ut3_masking.py` | `TestMasksConcatenate.refuses_what_does_not_fit` | `TestUt3ConcatenateMasks.refuses_what_does_not_fit` |
| c18 | ut3_concatenate: pieces of different N are widened, not refused | `ut3_operations.py` | no (the frontend widens first) | `TestUt3Concatenate.refuses_what_does_not_fit` |
| c19 | ut3_concatenate_masks: masks of different widths are widened, not refused | `ut3_masking.py` | no (the frontend widens first) | `TestUt3ConcatenateMasks.refuses_what_does_not_fit` |
| c20 | UT3Supercores.concatenate: N is the last piece's; n and r are the largest | `tucker_tensor_train.py` | **no** | no (frontend only) |

c9, c10 and c14 are in `ut3_widened` and `_widen_modes`, which only the frontend's `concatenate` calls here. A forty-first fault, `_all_of` letting another class through, was dropped before the tests were opened: the join still fails, with `AttributeError` for `TypeError`, so it gives no wrong result.

**Other seeds.** Fifteen of the faults that depend on the draw were run at 40 other seeds. Each was seen at every seed by the files that see it above, but for c4: the frontend file is green at 10 of 40 (mark C1).

### The four that no test saw

Shared by the snippets:

```python
import numpy as np, t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ut3_operations import ut3_concatenate
from t3toolbox.backend.algebra.ut3_masking import ut3_concatenate_masks
b = lambda *rows: np.array(rows, dtype=bool)
P = lambda dt, N: (np.full((1, 2, N), 1 / 3, dt), np.full((1, 2, 2, 2), 1 / 3, dt))     # one site, n = r = 2
```

**r3. The masks of one mode, reversed.** The two legs must change places. The arrays are tested with one mode, the masks are not.

```python
ut3.UT3Masks(b([1, 1]), b([1, 0, 0], [0, 1, 1])).reverse().tt_edge_mask
# faulty: [[1 0 0] [0 1 1]]        right: [[0 1 1] [1 0 0]]
```

**c5. A seam of rank zero.** Both legs have no real slot, so they fit, and the joined tensor is zero. No test of the family has an edge of rank zero.

```python
ut3_concatenate_masks([(b([1, 1]), b([1, 0], [0, 0])), (b([1, 1]), b([0, 0], [0, 1]))])[1]
# faulty: ValueError               right: [[1 0] [0 0] [0 1]]
```

**c15. A single precision piece before a double precision one.** All pieces have one precision in every test. That the result is double is numpy's rule for joining arrays; no docstring here states it.

```python
ut3_concatenate([P(np.float32, 4), P(np.float64, 4)])[1].dtype
# faulty: float32, and the second piece is rounded        right: float64
```

**c20. The largest `N` not in the last piece.** In `fitting_pieces` of the frontend file, `N` is 6, 4, 7: the last piece has the largest.

```python
ut3.UT3Supercores.concatenate([ut3.UT3Supercores(*P(float, 6), (5,)), ut3.UT3Supercores(*P(float, 4), (3,))])
# faulty: ValueError               right: UT3Supercores(shape=(5, 3), N=6, n=2, r=2)
```

## 2. The reading

`T` is the tensor of one stack element with both legs open; `mn`, `mr` are the Tucker and the bond masks. F is the frontend file, B the backend one; the two have the same tests, method for method. The letters are the marks below.

| Test | Its claim | F | B |
|---|---|---|---|
| Reverse, `definition` | `T(reverse x) = T(x)` with all axes in the opposite order; one mode too | A, C3 | A, C3 |
| Reverse, `orthogonality` | orthogonal toward core 1 of 4 becomes orthogonal toward core 2 | | |
| Segment, `definition` | `T(segment)` is the product of the cores `start..stop-1`; widths kept | A, C3 | A, C3 |
| Segment, `orthogonality` | cores that were orthonormal are so in the piece | C4, D | C4, D |
| Segment, `refuses_a_piece_without_a_site` | `start..stop` empty raises `ValueError` | B1 | B1 |
| Concatenate, `definition` | `T = X · Y · Z`, contracted over the legs; F: at the largest widths | A, C2, C3, E | A, C3, E |
| Concatenate, `one_piece` | `T(concatenate [x]) = T(x)` | | |
| Concatenate, `refuses_what_does_not_fit` | no piece, two stacks, and F: another class, B: another `N`, `n` or `r`, raise | A, B2 | A, B2 |
| Masks reverse, `definition` | `mn'[i] = mn[d-1-i]`, `mr'[i] = mr[d-i]` | G1 | G1 |
| Masks segment, `definition` | `mn' = mn[start..stop-1]`, `mr' = mr[start..stop]` | | |
| Masks segment, `refuses_a_piece_without_a_site` | `start..stop` empty raises `ValueError` | B1 | B1 |
| Masks concatenate, `definition` | the edges in order, a seam once; F: at the largest widths | E | E |
| Masks concatenate, `one_piece` | the masks of one piece are its own | | |
| Masks concatenate, `refuses_legs_with_different_real_slots` | `mr_x[d] ≠ mr_y[0]` at one seam, in one stack element, raises | B2, C1, E | B2, E |
| Masks concatenate, `refuses_what_does_not_fit` | no piece, two stacks, and F: another class, B: another `n` or `r`, raise | A, B2 | A, B2 |

### The marks

**A. Several claims in one test (10 tests).** The six definitions of the arrays also assert the dtype and, where it applies, the shape and the widths. The four `refuses_what_does_not_fit` are lists of separate refusals. All are short and easy to follow; no claim was unclear.

**B. A correct implementation could fail (10 tests).** All are about the wording of an error.
- B1 (4 tests). The pattern `'segment'` matches the noun in "a segment has at least one site; got start=2, stop=2 for d=4". That message names neither `ut3_segment` nor `ut3_segment_masks`. Reworded as "a piece has at least one site", it would fail the test. The message could name the function.
- B2 (6 tests). `'concatenate.*stack'`, `'ut3_concatenate.*width'` and `'bond 2'` ask for a word after the function's name, or for the place in one form of words. They do keep one refusal from passing for another.

Nothing compares bits, reads padding, or uses the ragged layer.

**C. An input that cannot show the mistake it is there for (9 tests).**
- C1 (F, the refusal of legs). "One element of the stack": a check that compares the unions over the stack (c4) is caught or not by the luck of the draw. Of the two wrong legs, the one with a real slot past the other's width differs in the union too, so c4 refuses it as it should. The rolled leg shows c4 only if the roll leaves the union as it was, at one of the two bonds. Green at 10 of 40 seeds. The backend file, whose second wrong leg has every slot real, sees c4 at 40 of 40.
- C2 (F, Concatenate). The largest `N` is in the last piece: c20 above. `n` and `r` are largest in the middle and in the first.
- C3 (6 tests). The single precision case asserts the dtype of the TT supercore only. Planted after the reading, and not among the forty: all three backend functions return the Tucker supercore in double precision. Both files stay green, at 5 of 5 seeds.
- C4 (2 tests). For the pieces `(0, 1)` and `(2, 4)` the piece's core 0 is orthonormal too (left-orthogonal in the first, right-orthogonal in the second), and the test passes over it, so for `(0, 1)` only the Tucker core is looked at. Little is lost: the tensor of the piece is fixed by `definition`, and with the other cores orthonormal that settles core 0.

**D. An identity that the test argues for itself (2 tests).** Segment, `orthogonality`: "toward the end nearest to core i if that is not in the piece". It holds: the cores are unchanged, those on one side of core `i` are all orthonormal in one direction. It says less than is true, see C4.

**E. A helper to study (6 tests, 2 helpers in each file).**
- `fitting_pieces`: the order in which the pieces are drawn, legs passed as ranks and as masks, and which width is largest where, have to be worked out against the defaults of `random_t3`.
- `joined`: the expected masks are made as `ut3_concatenate_masks` makes them, the first bond and then `[1:]` of each piece. In Masks concatenate, `definition`, this is close to a second implementation. The bonds written out one by one would be the definition.

**F. A claim made twice: none within a file.** Across the files every claim is made twice, which the guidelines ask for. `INPUTS`, `SLICES`, `NO_SITES` and the orthogonality helpers are copies.

**G. A claim expected and not found (5).**
- G1. Masks of one mode, reversed (r3).
- G2. An edge of rank zero, at a seam above all (c5); none in reverse or segment either.
- G3. Pieces of two precisions (c15).
- G4. The largest `N` in a piece that is not the last (c20).
- G5. The dtype of the Tucker supercore (C3).

That `concatenate` inverts `segment` is stated in the docstrings and not tested by name; the two definitions imply it.

### Lines, without blank ones

| File | Helpers | Constants | Tests | Helpers to tests |
|---|---|---|---|---|
| `test_cut_join_reverse.py` | 32 | 16 | 137 | 0.23 |
| `test_backend_cut_join_reverse.py` | 29 | 16 | 129 | 0.22 |

The copies, the battery of inputs that each fault was checked on, and the scripts are in `/media/nick/Expansion/t3toolbox_work/scratch/v15_check` (`plant.py`, `battery.py`, `seeds.py`, `demo.py`).
