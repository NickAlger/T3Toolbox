# Removing what the matcher arc kept that does not matter

_2026-12-20, by the orchestrator. Read first: `AUDIT_kept_looseness_2026-12-20.html` in this folder (the items A to H and where each is in
the code), the last two sections of `workshop_2026-12-14/OUTCOMES.md` (the maintainer's words of 2026-12-20), `CLAUDE.md`._

## The maintainer's rulings this rests on

- **An array is given as an array.** "There is no intention to support representation of arrays as nested lists; quite the opposite, the
  caller should supply arrays essentially everywhere." The exceptions: in the ragged layer a collection of arrays is a tuple or a list, each
  member an array; stacking and unstacking take trees of objects. Nesting does not extend down into an object.
- **A Python number may stand where an array with no axes is due** (firm): one member of an index for a single entry, `y` for one entry, a
  constant weight.
- **Masks are numpy boolean arrays.**
- **The notes on refusals stay; tests stop pinning their wording** (a lean).
- His aim for the arc: "to use judgement to decide what the mathematical definition of the functions is when it is unclear from the code, and
  annotate appropriately." His worry: "awkward code and the accumulation of mis-specified constraints which bind future work."

## What to do

| | Item | Do |
|---|---|---|
| A | The parser reads a nested list of integers as an array under the tag `int` (`_nested_integers`, the `int` branches, the reading of a list given to a `uniform` or `ragged or uniform` leaf as ragged) | Remove it, with its tests and its line in `docs/type_patterns.md`. An integer array is given as an array. |
| B | An entries index whose members may be nested lists or lists of traced scalars (`packing._index_member`, `_require_index_members`, the annotations `Sequence[Union[NDArray, int, Sequence]]` and their "(nested) list" comments, `_INDEX_RULE`, the tests that run every form) | A member of an index is an integer array, or a Python integer (an array with no axes). State that once in each signature and remove the reading of lists. `LeastSquaresBatch.take`'s indices are an array. |
| C | `asarray` before the parse in four `linalg` functions; `test_a_nested_list_is_still_a_matrix`; the ten `WITHOUT` entries; the two keys on test mode's list | Remove: a matrix is an array. |
| D | The engine's entry reads a uniform frame's masks for shape only (float 0/1 masks; `test_float_0_1_masks_are_the_boolean_masks`; "decision 153") | `HOST bool`, as everywhere. The test goes; where a note in `dev/` records decision 153, add a line that it is withdrawn by the ruling above. |
| E | `aligned_padded_frame` (both layers): `x_old` with a stack of its own; the corewise `curvature_precompute` (both layers): an `Optional` gradient | State the mathematics: `x_old` on `x0`'s stack `C`; the gradient a tangent. Correct the calls of the two tests that passed otherwise (`test_zero_rank_old_points`; `tests/backend/test_uniform_curvature.py` about line 753), keeping what each test is for. |
| F | The rule for a class that states no field types (`_classes_passed_over`, `_PASSED`, test mode's `_passed_over`, its tests, its lines in the docs) | Remove, if nothing in the library needs it: the audit's sweep found no use. If something does, stop and say what. |
| G | Tests that pin the wording of refusals | The notes and `first=` stay as they are. Where a test asserts a sentence of a note or the parser's prose, make it assert the exception's type and the argument it names (a name such as `sample[2]` or `frame.U`, the letter where the test is about a letter). Shrink the tables of expected sentences (`tests/test_ragged_sequences.py` has about 470 lines of them) to that. Do not delete a test of a refusal: change what it pins. |

Not to do: H of the audit (the uniform `G_dot` at two widths); the two predicates; anything of the fitting layer's shape (the next piece of
work); any new rule about inputs beyond these rulings (the maintainer wants to talk examples through first): if a case is not settled by
the rulings above, leave it as it is and list it.

## What good looks like

The code gets smaller. Each signature touched says what the thing is, with no remark about what else is put up with. No new helper, option
or test table is added to make a removal neat. Where removing an acceptance leaves a function with a line that only served it, the line goes.

## Checks

Foreground, in pieces under two minutes. The nearest tests of each file touched; `tests/test_type_patterns.py`, `test_comment_checks.py`,
`test_signature_comment_ratchet.py`, `test_laws_from_comments.py`; test mode with `check-findings` (the list should lose the two `linalg` keys:
4 left); the doctests of pages and modules touched; `docs-check`; the `tttt` environment imports. A CHANGELOG entry under "Changed —
breaking": what is no longer accepted, in a few lines. The orchestrator runs the whole gate.
