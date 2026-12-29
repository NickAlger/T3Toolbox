# Cutting, joining and reversing a uniform T3: report on the new tests

`tests/uniform/test_cut_join_reverse.py` (15 tests) and `tests/uniform/test_backend_cut_join_reverse.py` (15 tests), about 2 seconds together.
They also pass at five other sets of seeds, and with the signatures checked (`T3TOOLBOX_TYPE_TEST_MODE`): no finding.

## About the library

None of the twelve functions computes anything wrong. Four small things:

**A. `concatenate` flattens nested pieces.** The signature says a sequence of `UT3Supercores` (of `UT3Masks`), in order. `_all_of` in `masks.py`, written for
`stack` too, walks nested tuples and lists, so a tree is joined without a word:

    ut3.UT3Supercores.concatenate([(x, x), x]).shape        # (4, 5, 6, 4, 5, 6, 4, 5, 6)

A generator is also taken, and there the `list(pieces)` looks deliberate; the signature says `Sequence`. Not tested, either way.

**B. A dead default in both `concatenate` methods.** `max((...), default=0)` with the comment "no piece: refused below". No piece is refused by `_all_of` in the
line above, so the default is never used and the comment is wrong.

**C. Errors that name another function, or none.** A user of `UT3Masks.concatenate` reads `ut3_concatenate_masks, at bond 3: ...`, and one of
`UT3Supercores.concatenate` with two stacks reads `ut3_concatenate: ...`. `segment` says `a segment has at least one site; got start=2, stop=2 for d=3`, which
names neither the method nor the class. The tests ask for "concatenate", for the bond, and for `start` and `stop`.

**D. What a signature leaves in a comment.** `UT3Supercores.segment` and `ut3_segment` state right-orthogonality as a property and left-orthogonality in the
trailing comment; for `reverse` both are in the comment. So the signature check in CI does not see those. All are true, and tested here.

## Results that stand only in the tests

No bounds. One elementary statement: if the cores are orthogonal toward core `i`, the reversed ones are toward core `d-1-i`. Reason: `reverse`
keeps each core with its two bonds exchanged, which turns the condition for left-orthogonal into that for right-orthogonal.

## What the older tests check

Added after reading them: a chain of one mode (`reverse`), and in the backend a seam where one leg has more real slots than the other.

Left out:

| Older check | Why |
|---|---|
| cut, then join, gives back the chain (tensor, masks, cores) | follows from the definitions of the two, each tested. Checked together, a failure does not say which |
| masking commutes with each function (`TestTheTwoHalves`, `TestCutting.test_the_masking`) | a statement about padding. What it is for, that slots stay in place, is seen by reading results through the masks, with junk elsewhere |
| equality of cores bit by bit | bits |
| a piece is the ragged piece | the other layer |
| the slots listed in the error at a seam, and its sentence | wording. The bond it names is tested |
| legs with fewer real slots, or none in common | one leg having more is tested from both sides of a seam, and other slots as well |
| closing vectors change places under `reverse` | both legs are open in the new test, which contains it |
| `concatenate` takes a generator | not in the signature; see A |
| the return is a tuple of two numpy arrays | every test unpacks two arrays and uses them |
| every cut of chains of 1 to 3 modes | chosen cuts instead: both ends, the middle, one site, negative and out of range |
| all other operations done on the pieces (`TestCutting.test_what_keeps_the_tensor`, `test_a_multiple`, `test_widened`, `test_a_seam_of_frames`) | tests of those operations, for their families. **They should not be lost when the file goes** |

## The guidance page, the reference module and the script

- **The `junk` line of the script does nothing here.** It fills padding only where supercores stand next to their masks in a returned tuple, and these methods
  return one or the other. That the tests do not depend on padding is so by reading them: beyond shapes and dtype, a result is only read through
  `real_blocks` or `dense_element`.
- **Backend functions without masks.** The page says such a function reads every slot as real. For these three that misses half of the contract: slot `k` must stay
  slot `k`, or the masks no longer fit. With every slot real, a function that permuted the slots of the Tucker edges would pass. So the backend tests use inputs with
  masks and read the result through them. A sentence on the page may help the next family.
- The reference module had all that was needed. `legs=` taking another object's mask made fitting pieces easy.
- `assert_orthogonal_toward` stands in both files, 9 lines each. If other families write it too, it belongs beside `orthogonal_t3`.

## After the check

`cut_join_reverse_check.md` planted forty faults, of which four were seen by neither file. On the checker's copies, the revised tests see all but c15, at each of
three seeds tried. The tests pass on the library at 100 seeds, and there are still 15 in each file.

Changed:

| Item | Change |
|---|---|
| r3, G1: masks of one mode | a case in the definition of the reversed masks |
| c5, G2: a seam of rank zero | a case in the definition of the joined masks |
| c20, C2, G4: the largest `N` in the last piece | the piece in the middle now has the largest `N`, `n` and `r`, so taking the widths of the first piece or of the last fails |
| C1, c4: one element of the stack, by luck of the draw | the legs that do not fit are written out: only the second of two elements is wrong. For other slots and for more slots, the union over the stack is that of the right leg |
| C3, G5: dtype of the Tucker supercore | both supercores are compared |
| C4, D: orthogonality of a piece | the test now claims what the signature states: a piece of a right-orthogonal chain is right-orthogonal, one of a left-orthogonal chain left-orthogonal. The clause about the nearest end is gone |
| E: `joined` | the edges of the joined chain are written out one by one, in place of the library's concatenation |
| E: `fitting_pieces` | the outer pieces are drawn first and the middle one takes the legs of both. The docstring says which piece is widest |
| B1: the word "segment" | the tests ask for `start` and `stop`, the arguments at fault |

Not taken:

| Item | Why |
|---|---|
| c15, G3: pieces of two precisions | the brief leaves mixed precision out |
| A: several claims in one test | shape, widths and dtype are parts of one result, checked where it is made. The refusals are a list of one line each. Splitting them adds setup and no strength |
| B2: a word after the function's name, and the bond | they name what is wrong, and without them one refusal could pass for another, as the check says too |
| G2 for the arrays, and for `segment` and `reverse` | the functions of the arrays do not see ranks, and those two compare no real slots |
| C4, core 0 of the piece of a right-orthogonal chain | it is orthonormal too, but "right-orthogonal" does not claim it, and the tensor is fixed by the definition |
| F: `INPUTS`, `SLICES`, `NO_SITES` and the orthogonality helper stand in both files | a shared module for them would be one more thing to read |

## The fault script

Run on the revised tests.

Every fault is seen, and no allowed change turns a test red. `concatenate`, its masks, and `reverse` have no argument the script can plant a fault on, so five more
were planted by hand, and each was seen: bonds not exchanged; bonds not exchanged in a chain of one mode; a seam checked in one direction only; only the first seam
checked; the Tucker slots of the TT cores in the opposite order.

    target: t3toolbox.uniform.tucker_tensor_train.UT3Supercores.reverse
    tests:  tests/uniform/test_cut_join_reverse.py
      unchanged                            green    3.4 s
      nudge                                green    2.4 s   wanted green  ok
      junk                                 green    2.2 s   wanted green  nothing to change
    target: t3toolbox.uniform.tucker_tensor_train.UT3Supercores.segment
    tests:  tests/uniform/test_cut_join_reverse.py
      unchanged                            green    2.4 s
      ignore:start                         red      2.4 s   wanted red    seen
      ignore:stop                          red      2.4 s   wanted red    seen
      nudge                                green    2.2 s   wanted green  ok
      junk                                 green    2.2 s   wanted green  nothing to change
    target: t3toolbox.uniform.tucker_tensor_train.UT3Supercores.concatenate
    tests:  tests/uniform/test_cut_join_reverse.py
      unchanged                            green    2.5 s
      nudge                                green    2.2 s   wanted green  ok
      junk                                 green    2.3 s   wanted green  nothing to change
    target: t3toolbox.uniform.masks.UT3Masks.reverse
    tests:  tests/uniform/test_cut_join_reverse.py
      unchanged                            green    2.5 s
      nudge                                green    2.3 s   wanted green  nothing to change
      junk                                 green    2.3 s   wanted green  nothing to change
    target: t3toolbox.uniform.masks.UT3Masks.segment
    tests:  tests/uniform/test_cut_join_reverse.py
      unchanged                            green    2.8 s
      ignore:start                         red      2.7 s   wanted red    seen
      ignore:stop                          red      2.7 s   wanted red    seen
      nudge                                green    2.4 s   wanted green  nothing to change
      junk                                 green    2.8 s   wanted green  nothing to change
    target: t3toolbox.uniform.masks.UT3Masks.concatenate
    tests:  tests/uniform/test_cut_join_reverse.py
      unchanged                            green    3.0 s
      nudge                                green    2.5 s   wanted green  nothing to change
      junk                                 green    2.5 s   wanted green  nothing to change
    target: t3toolbox.backend.algebra.ut3_operations.ut3_reverse
    tests:  tests/uniform/test_backend_cut_join_reverse.py
      unchanged                            green    3.4 s
      nudge                                green    2.4 s   wanted green  ok
      junk                                 green    2.6 s   wanted green  nothing to change
    target: t3toolbox.backend.algebra.ut3_operations.ut3_segment
    tests:  tests/uniform/test_backend_cut_join_reverse.py
      unchanged                            green    2.9 s
      ignore:start                         red     11.1 s   wanted red    seen
      ignore:stop                          red      8.8 s   wanted red    seen
      nudge                                green    2.6 s   wanted green  ok
      junk                                 green    2.9 s   wanted green  nothing to change
    target: t3toolbox.backend.algebra.ut3_operations.ut3_concatenate
    tests:  tests/uniform/test_backend_cut_join_reverse.py
      unchanged                            green    3.1 s
      nudge                                green    2.8 s   wanted green  ok
      junk                                 green    2.6 s   wanted green  nothing to change
    target: t3toolbox.backend.algebra.ut3_masking.ut3_reverse_masks
    tests:  tests/uniform/test_backend_cut_join_reverse.py
      unchanged                            green    3.0 s
      forget:masks                         red      3.5 s   wanted red    seen
      nudge                                green    3.3 s   wanted green  nothing to change
      junk                                 green    3.1 s   wanted green  nothing to change
    target: t3toolbox.backend.algebra.ut3_masking.ut3_segment_masks
    tests:  tests/uniform/test_backend_cut_join_reverse.py
      unchanged                            green    3.2 s
      forget:masks                         red      6.4 s   wanted red    seen
      ignore:start                         red      3.1 s   wanted red    seen
      ignore:stop                          red      2.6 s   wanted red    seen
      nudge                                green    2.5 s   wanted green  nothing to change
      junk                                 green    2.3 s   wanted green  nothing to change
    target: t3toolbox.backend.algebra.ut3_masking.ut3_concatenate_masks
    tests:  tests/uniform/test_backend_cut_join_reverse.py
      unchanged                            green    2.7 s
      nudge                                green    2.1 s   wanted green  nothing to change
      junk                                 green    2.3 s   wanted green  nothing to change
