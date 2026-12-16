# Stage B4: frames and tangents parse their arguments

_2026-12-15, by the orchestrator, for the implementers of stage B4. Read first: the project guide; `PLAN.md`
sections 2 to 4 and 7; `B2_BRIEF.md` and `B3_BRIEF.md` (their rules and their way of working apply here unless
this page says otherwise); the last three sections of `workshop_2026-12-14/OUTCOMES.md` (the maintainer's
answers at check-in 3); `WORKED_EXAMPLES.md` 5 (`tv_retract`), 6 (`tv_to_dense`) and 10. Models of converted
files: `backend/algebra/t3_operations.py`, `t3_linalg.py` and `tucker_tensor_train.py`, with their argument
tests. Then this page._

## The goal

Every public function on frames, tangents and coordinates of the ragged layer that has implicit type constraints
opens with a parse by `match_types`, reads its sizes and stacks from it, and has true comments in the canonical
language. Then the frontend classes over them parse under their own names. Four parts, one implementer each, in
this order; each part is reported, reviewed where its bodies were restructured, and committed before the next.

| Part | Files | Notes |
|---|---|---|
| B4a | `backend/algebra/fv_operations.py`, `fv_conversions.py`, the `fv_*` functions of `sharing.py` | `fv_to_t3` and `t3_to_dense` change together (below); `fv_require_legs_open_or_size_one` is replaced |
| B4b | `backend/algebra/tv_operations.py` | worked examples 5 and 6; `_tangent_stack_split`, `_over_stack` go |
| B4c | `backend/algebra/padded_frames.py` | 41 unreadable comments; numbers must not move by a bit |
| B4d | `tangent_vectors.py`, `corewise_vectors.py`, `manifold.py` (their ragged classes and methods) | the frontend, as B3c did; ends with the whole gate |

The uniform twins (`ufv_*`, `utv_*`, `UT3*` classes) are stage B5 and the sampling methods stage B6: leave both,
comments included. A function both layers call keeps working for both.

## Stacks: the maintainer's rule (2026-12-15)

- Within one object every part carries the object's stacks, with exactly the same sizes. A size of 1 never stands
  for a larger one inside an object.
- A tangent is the case with an extra leading stack by design: its frame is at `C`, its coordinates at `K+C`. The
  patterns name both (`FRAME` at `C`, `COORDINATES` at `K+C`); the `C` they share agrees exactly, and `K` is what
  the coordinates have beyond it. This is the place he sees room for confusion, so a refusal here must read
  plainly: check the message for coordinates whose stack does not end in the frame's, and for a frame and
  coordinates given in the wrong order.
- **`fv_to_t3` returns an honest T3 with stack `K+C`**: every core is promoted to `K+C`, the frame's cores
  included. He accepts the extra memory. `t3_to_dense` then requires one stack like every other T3 function; its
  tolerance of per-core stacks, and the helper that served it if no caller is left, go; so do its two keys on
  `tests/comment_test_mode_findings.json` and the changelog's sentence that names it as an exception.
  `tv_to_dense` must give the same numbers.

## Other rulings that bear on this stage

- **The four classes** for an input accepted today beyond the comment (`B3_BRIEF.md`, rule 1). An input that
  works and has a meaning is never refused on your own judgement. The last time an implementer narrowed an
  argument because "no caller passes more", it refused one scale per stack element, which worked and was right:
  that no caller in the library passes something is not evidence that it means nothing. If it computes the right
  thing today, it is class (i); if the language cannot state it, leave the argument unparsed, with an `UNPARSED`
  entry.
- **Ragged works with ragged and uniform with uniform.** Mixed is a `TypeError` that says how to convert. For the
  frontend classes, `_refuse_other_layer` in `tucker_tensor_train.py` is the model.
- **A vector of the wrong length is refused.** `fv_coordinates_from_vector`, and so `T3Tangent.from_vector`, still
  reads only the start of a longer vector: refuse it, as `t3_from_vector` now does, and update
  `docs/howdoi/outside_tools.md`, which says so.

## Spaces

Coordinates are where the spaces `X` and `X*` are written (`PLAN.md` P12): `X` on a tangent's coordinates, `X*`
on a cotangent's and on the blocks of a gradient, in the comments of each function as it is converted. A frame
and a base point's centers get none unless the function's mathematics says which. `tangent_vectors.py` dropped
prefixes that its uniform twin kept: restore them. The static checks of stage A3 and the laws of stage A4 read
these comments. A4's table of supplied spaces (`tests/test_laws_from_comments.py`, `SUPPLIED`) loses a row when
a comment now says it; a row that no function needs fails its test.

## Boundaries

`docs/contributor/boundary_internals.md` before anything else. Frames have two legs at each end, and a metric or
a gauge needs each leg open or of size 1.

- `require_open_or_size_one` (`tt_operations.py`; plain values from the parse, the reason as words) replaces
  `fv_require_legs_open_or_size_one`. The old helper has callers in `ufv_operations`, `utv_operations` and
  `uniform_tangent_vectors`, which are B5's: keep it for them, and remove it only from your files.
- The metric family's boundary is `METRIC_BOUNDARY` (`'ones' | None`): an array is refused, with the caller's note
  on what to do (`notes=`).
- `tv_squash_tails` refuses a `K+C` boundary vector that `tv_to_dense` accepts (`PLAN.md` section 12). Do not
  settle it: report what each would compute.

## From part B4a and its review (2026-12-15)

- **An argument that is an object is given whole, and a piece that stands on its own is an object too** (the
  maintainer agrees with the broad idea, with two cautions, 2026-12-15).
  - Where a function's argument is a frame, a pair of coordinates or a T3, all its parts are there: half of a pair,
    `(V, ())`, or a frame without a store is refused, also by a function that reads only the other part. List such
    refusals.
  - **This does not change signatures.** A function that takes a piece keeps taking the piece. "There are some
    circumstances where a piece of an object makes sense independently, for example the tt cores within a t3 form
    their own independent unit, and it would be inappropriate for tt-based operations to require passing tucker
    cores." The Tucker factors are another such unit.
  - A caller that passes a pair with an empty half is a sign that the function is about the piece. Report it; do not
    change the signature on your own.
  - **Three signatures do change, in B4d, by his decision, and their names with them.** They take the Tucker factors
    alone, not a T3, because factors may be shared around a center that is not a TT (a plain Tucker decomposition, a
    tree Tucker network):

    | Today | Becomes |
    |---|---|
    | `t3_sharing_residual(x, sharing)` | `tucker_sharing_residual(tucker_factors, sharing)` |
    | `t3_tucker_factors_shared(x, sharing, ...)` | `tucker_factors_shared(tucker_factors, sharing, ...)` |
    | `t3_tie_tucker_factors(x, sharing)`, returns a T3 | `tucker_tie_factors(tucker_factors, sharing)`, returns the tied factors; a T3's caller keeps its TT cores |

    Callers are in `tucker_tensor_train.py`, `fitting.py`, `manifold.py` (line 735 passes `(tucker, ())` today), and
    wherever a grep finds them, docs and how-do-I pages included. No alias is kept for the old names; `CHANGELOG.md`
    gives old and new. Read `docs/contributor/refactoring_methodology.md` first. The uniform twins read masks with the
    factors: if the same form is natural there, propose it with names and leave the change to B5.
- A tangent stack of size 1 beside a larger one, on two tangents, is refused: size 1 stands for a larger size only
  where the pattern marks it.
- `tv_to_dense` (B4b) builds all `2d` terms before summing them. Since `fv_to_t3` promotes each term to `K+C`, under
  jax that holds `2d` promoted frames at once, where it held one. Sum each term as it is made.
- **Annotations never get weaker** (`PLAN.md` P16). A frame is a `typ.Tuple` of four sequences, spelled out, never
  `typ.Tuple[typ.Sequence[NDArray], ...]`. Put every annotation you changed in your report, old and new.
- **Public or plumbing** (the maintainer, 2026-12-15): a function that is mathematics, or that helps a user with our
  conventions where they meet them, is judged by what an input means; plumbing is judged by what the library passes.
  The plumbing agreed so far is in OUTCOMES ("three classes, not two"); in doubt a function is not plumbing.

## Findings known in these files

- `_tangent_stack_split` (its ragged copy) and `_over_stack` exist only to read stacks: the parse replaces them.
- `_check_pinned_operands` in the survey notes, `_check_lift_lengths`, `_check_gauge_scale_shape`: what a parse
  states goes, what it does not stays a line.
- `padded_frames.py` refuses boundary bonds other than 1. That is a stated limitation: keep it, and keep its
  wording as a limitation.
- `tests/test_boundary_rule_frames.py::test_a_closing_array_raises` accepts either exception on the ragged layer, because
  four methods of `T3Frame` still raise the old `ValueError`: once B4d has converted them, pin the `TypeError`.
- The refusals of `T3Frame`, `T3Tangent` and the geometries are pinned in many tests; re-pin to names only what
  your change breaks.

## Checks

As in `B3_BRIEF.md`, with these in addition:

- **Old against new, by yourself, before you report**, for every function whose body you changed: the previous
  module from `git show HEAD:path` under another name in a scratch folder; random inputs with every size
  distinct, `C` and `K` each empty and not, open and closed ends, every boundary form, numpy and jax. Report three
  numbers: calls both accept (which must be bitwise equal), calls newly refused, calls newly accepted. List every
  kind in the last two.
- One whole-suite run per part under test mode, then `check-findings`, then `write-findings` if findings went.
- The how-do-I guard on all pages. If a docs page relies on something you refuse, stop and report it.
- B4d ends with the whole gate.

## The final message of each part

As in `B3_BRIEF.md`: the report in markdown, the class (iii) and class (iv) lists as tables, the three numbers of
the comparison, and every docs page whose prose changed.
