# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/units/engine_boundaries/...`). The unit's `README.md` says what each
section bears on.

---

## The conventions left open by the planned arc (2026-12-14 to 12-18)

_From `dev/units/engine_boundaries/graded_boundary_messages.md`, lines 29 to 47; now at `dev/units/engine_boundaries/graded_boundary_messages.md`._

**Note, 2026-12-20:** Copied, not moved: the note stays in `dev/units/engine_boundaries/`.

##### Open, to be settled in the design

The ten questions of `SEGMENTS_AND_ENVIRONMENTS.md`, section 4. Two of them are the maintainer's and wait for him:

- **The default environment: closed with ones, or open?** (2026-12-14: "we need to do this eventually"; this arc is
  probably the time.) Today every boundary argument defaults to `'ones'`. Open is the universal form and the one
  the metric and the gauge are right for. The default is not to be changed before he decides.
- **How a boundary argument is written.** Today it is `None` (open), `'ones'`, or a vector, and the maintainer finds the
  union "somewhat awkward" (2026-12-15): were open the default, a user would pass an array of ones, but "in practice open
  boundaries are the weird case, and ones are the common case, so we need to keep ones as the default". Left for this
  arc. One idea, not decided: a word for each named environment, `'ones'` and `'open'`, and no `None`, which in Python
  usually reads as "nothing given".
- **`t3m` closes its operands' boundary legs with ones whenever a truncation is asked for, and not otherwise** (found 2026-12-18; the
  maintainer: "Leave the t3m boundary issue for graded boundary messages"). For TT ranks `(2,2,3,3)` and `(3,2,2,2)`, `x.t3m(y)` has TT ranks
  `(6,4,6,6)`, the exact product, and `x.t3m(y, max_tt_ranks=50)` has `(1,4,4,1)`, in all three methods. It is documented, and it is a
  leg closed inside a function, on a condition the caller may not think of as changing the object. To settle: whether a truncating
  product takes boundary arguments like the other functions, keeps the legs open, or raises on a wide leg closed by default.
- **A second look at the boundary calls made in the redesign** (2026-12-13: they stand, and are worth revisiting
  here). They are listed in item 9 of that section.

---

## Small things the redesign left at the boundary

_From `dev/units/engine_boundaries/graded_boundary_messages.md`, lines 58 to 75; now at `dev/units/engine_boundaries/graded_boundary_messages.md`._

**Note, 2026-12-20:** Copied, not moved.

##### Small things the redesign left at the boundary

None is wrong; each is a place where the present behaviour was chosen with only vectors and open legs in view.

| What | Where it was noted |
|---|---|
| `x + s` for a scalar `s` has no clear meaning on a tensor with an open leg | the redesign's proposal |
| `concatenate` names a join of chains on `TuckerTensorTrain` and a direct sum on the weights classes | the same |
| A tensor's `allclose` and `to_vector` take no boundary arguments | slice 2a |
| The ambient transposes return a T3 that is meant with its legs open, and nothing in the object records that | slice 9 |
| On a uniform stack whose elements have open legs of different real lengths, `project_ambient` and `transport` with `None` raise | step 5b |
| With open legs, the data `y` and a full weight must have the legs' exact sizes; size 1 is not allowed there | slice 9 |
| A tangent's `squash_tails` takes a closing vector per frame, its `to_dense` one per tangent | step 5b |
| A tensor's `has_minimal_ranks()` on a wide leg answers for the leg closed with ones; a frame's raises | slice 10; `docs/boundary_legs.md` says so |
| An open leg runs as extra sample axes, so every sweep costs a factor `r0 · rd`; the alternative is a leg letter in each step's contraction | a Part 2 question: `dev/refactor/IDEA_open_leg_leaves_for_part2.md` |

The slices are those of the redesign's build notes,
`dev/archive/simplification_redesign_2026-12-14/design/build_notes.md`.

---

## The maintainer on how a boundary argument is written (2026-12-15)

_From `dev/archive/matcher_arc_2026-12-20/workshop_2026-12-14/OUTCOMES.md`, lines 414 to 419; now at `dev/archive/matcher_arc_2026-12-20/workshop_2026-12-14/OUTCOMES.md`._

**2. Boundaries: the union with `None` and `'ones'` "feels somewhat awkward".** If open (`None`) were the default, a user
would pass an array of ones and much would resolve; minimalism argues that open is the most natural. "But in practice
open boundaries are the weird case, and ones are the common case, so we need to keep ones as the default. It seems like
there must be a better way to handle it. I don't know. If you have any good ideas, I'd like to hear them. But if nothing
immediately comes to mind we can go with it how it is for the remainder of the matcher arc and revisit the issue in the
graded boundary messages arc."
