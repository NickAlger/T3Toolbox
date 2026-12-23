# U2. The annotations and the type language

**In progress. Read `START_HERE.md` first**: the goal, the reasons, what is built and what comes next.

**Purpose.** Make what the signatures state (their annotations: Python's type with a `Spec` beside it,
`docs/type_patterns.md`) match the intended mathematics wherever the two differ, since the annotations are the
definitions later work builds on; and the first trial of the tentative guidance
(`dev/units/annotations/GUIDANCE_tentative_what_a_signature_says.md`).

The maintainer, 2026-12-20: "after the mini-arc, we will have a more detailed session where we look more carefully at
the annotations and language and try to align things with the intended mathematics where there are differences; this
will be back and forth discussion rather than independent work. Getting the annotations right is key because they
serve as the definitions which all future work will build on."

**Kind of session.** With the maintainer throughout; mechanical remainders afterwards as independent work.
**Size:** large. **Depends on:** nothing (U1 is done). **Waiting on
it:** U8 (boundary conventions), U9 (the engine), U13 (closeness and tolerances, better after), U19 (API surface).

## Items

Sources: `M/` = `dev/archive/matcher_arc_2026-12-20/`; `OUTCOMES` = `M/workshop_2026-12-14/OUTCOMES.md`; `LF` =
`dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`; `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`;
`09` = `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`. Checked against the code of 2026-12-20 (**ran**, **read**,
**grep**, **no**). Kind: **D** design question, **B** build, **F** fix, **Doc**, **I** investigation, **H** housekeeping.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | `typ.Any` in signatures: 293 lines (not imports); 37 in the dense reference, 33 in `sampling_variables.py`, the rest scattered (the optimization ones were typed in U1) | `M/PLAN.md` §10; the arc's report, "Noticed" | grep | D per case, then B |
| 2 | Record that the rule of check-in 2 for inputs outside the stated type ("never refused on a default") is withdrawn and the tentative guidance stands in its place. The maintainer answered "Yes" on 2026-12-20; recorded in `M/ARCHIVED.md` and here | `M/AUDIT_kept_looseness_2026-12-20.html` Q3; OUTCOMES last section | — | done (record) |
| 3 | The tentative guidance on trial over the next units; then a home in `docs/contributor/`, or edits. The maintainer: "The tentative guidance is subject to change as we work through the units" (2026-12-20) | `dev/units/annotations/GUIDANCE_tentative_what_a_signature_says.md` | read | D at the end of the trial |
| 4 | The stacks of a corewise vector. The classes have one stack; the maintainer's model is that the point carries `C` and a perturbation `K+C`; the masks of a stacked uniform corewise vector are undecided. "Note it for later" (2026-12-18). Full note in `carried_over.md` | SR "The stacks of a corewise vector"; OUTCOMES 2026-12-18 | read `corewise_vectors.py` | D then B |
| 5 | T6, the `K` stack of tangents independent of the frame stack `C`: closed as settled (kept, `tangent_stack_shape=`) by the maintainer on 2026-12-20, "but these are subject to re-consideration in graded boundary messages units" | SR T6 | read | closed; may be reopened in U8/U9 |
| 6 | `stack_frame` (both layers, cotangents too) fails on leaves whose frames are already stacked (`ValueError ... disagree on C`): a stated limitation, or support it | LF line 855 | ran | D then F/Doc |
| 7 | `UT3CorewiseTangent.data` is still a plain-UT3 tuple with shape and masks; the rest of the uniform coordinates are bare pairs | SR "What the redesign left" | no | D |
| 8 | **DONE 2026-12-22, as comments in the present notation.** As types they were tried: every object that holds a record was then parsed, and a record alone does not say which axes are samples and which are stacks, so nothing could be checked. `HeldVariables` fields are comments in the old notation beside `_SHAPES`, not annotations (`sampling_variables.py` about 1069) | `M/STATUS.md` top; report E | read | B or D |
| 9 | **DONE: it reports none.** The column checker (`tools/check_signature_columns.py`) reports 27 lines: 16 older (`padded_frames`, `sharing`, `common`, `contractions`, `corewise`), 11 in `manifold.py`'s overload stubs (probably a false alarm) | `M/STATUS.md` | ran | B + I |
| 10 | **DONE 2026-12-22: the spaces are written in `backend/optimization/geometry.py`; the frontend has them from its classes.** `space=` not written in the geometries' signatures; writing it brings them under the movement laws of `tests/test_laws_from_comments.py`. U1 is done | `M/STATUS.md` (B7a) | read | D then B |
| 11 | Left out of the matcher arc by its plan: the data side as classes (`c` against `z`); an arrow convention for plain T3 cores; mask values in a type pattern (that one waits on traced masks, U10) | `M/PLAN.md` §10 | — | D |
| 12 | 09 A9: base-point arrows; where the site index goes; ambient transposes and the metric (in `carried_over.md`) | 09 A9 | no | D |
| 13 | 09 A22: four readings of the maintainer's decisions never confirmed (row 3.7 stacks; frames squashed by default; ...) (in `carried_over.md`) | 09 A22 | no | D (confirm) |
| 14 | `size` per element against `data_size` per stack; a tangent's `data_size` counts its frame (LF #39, #43): what they mean | LF | ran | D/Doc |
| 15 | Functions split by kind (`probe_*`, `apply_*`, `entries_*`): simplification question 6; in effect answered by the matcher arc keeping them separate (strict shape typing: an output type does not depend on a string). Not recorded as answered | SR question 6 | — | H (one line) |
| 16 | The docs build writes the shapes into each parameter list from the annotations, the docstring holding words only. The maintainer, 2026-12-15: "Let's try the build for now and see how it goes for the rest of this arc. We may change this later." Cost named then: `help()` does not show the shapes neatly. Not revisited since | OUTCOMES "Objects, boundaries, the docs" item 3 | no | D (confirm) |
| 17 | `SharedFrameData`: the maintainer asked (2026-12-16) whether its ragged and uniform forms could be one, as `LiftFactors` now is ("a difference in form between ragged and uniform is a code smell") | OUTCOMES 2026-12-16 | no (`LiftFactors` was unified; this one not checked) | D then B |
| 18 | Two extensions of the type language, from U1's inventory of hand-written checks (2026-12-20): a lower bound on a length (`d >= 1`, `m >= 1`: `_require_modes` and about 15 sites in `jets`, `packing`, `data_preparation`; whether `d = 0` is refused at all is U14's) and equal padded widths across arguments (`probe_data_metric`, `ut3_unscale_modes`). With them those hand checks go | U1 planning, 2026-12-20 (`dev/archive/fitting_layers_2026-12-21/README.md`, decisions) | read | D then B |
| 19 | A `Union` whose classes partly state field types is refused, as a parameter and in a field; a field cannot hold a `Union` of several typed classes. Met in U1: solved for `geom` by a base class (`GeometryOps`); the backend `LocalModel.batch` stays `Any` with a comment. No change to the language is proposed: he is wary of small additions (2026-12-21, `dev/archive/fitting_layers_2026-12-21/README.md`, piece E) | U1 piece F | ran | D |
| 20 | The known findings of test mode, on `tests/comment_test_mode_findings.json`: signatures that need one class twice with different sizes or in another form: `pack_batch` (ragged in, uniform out), `_minimal` (other ranks out), and `newton_cg`, `make_newton_display`, `_same_kind_and_order` (a second batch with its own `W`) | U20, CI | ran | D |
| 21 | After a refusal the parser sometimes adds "The call fits with a and b exchanged" where that is beside the point | the matcher arc | no | D |
| 22 | **DONE 2026-12-22 (`PRECONDITIONS_proposal.md`).** **Preconditions, limitations and guarantees in the signatures** (the maintainer, 2026-12-21): the design is done here, the build is a unit of its own right after. `PRECONDITIONS_proposal.md`, with what is agreed and what is open | the maintainer | read | D |
| 23 | **DONE 2026-12-22** (`report_uniform_notation_2026-12-22.html`). **The uniform layer gets a notation of its own** (the maintainer, 2026-12-21): the array's real shape, and which mask is on each axis, instead of the ragged `len` and `elm_shape`. Today a uniform rank letter is checked against nothing: two T3s of other ranks and paddings pass under the same letters. Six signatures both ways: `uniform_notation_draft_2026-12-21.html`. It replaces the plan to teach the matcher to read the masks of the old notation, and comes before stage 2 of the properties | the maintainer | ran | D |
| 24 | The spaces on the arrays of the engine's steps, worked out from the graphs by the audit: `tools/engine_step_spaces.patch`. The comment checker reports 71 disagreements with it: it would have to know `F_leaf` as jet axes, and that an array may belong to one site of an object in `V_i`, `X` or `X*` | the signature audit, 2026-12-22 | ran | F |

## Left from the signature audit (2026-12-22)

Seen, not done; none gives a wrong answer without a word.

| What | Where it belongs |
|---|---|
| Two uniform T3s padded to different mode widths `N` are refused by `+`, `-`, `inner`, `allclose`, `ut3_weighted_inner`; nothing needs it. The how-do-I pages `errors` and `ragged_uniform` show the refusal | U18 |
| `UT3.concatenate` and `ufv_concatenate` refuse a seam whose masks have equally many real slots in other places. `ut3_masking._real_slots_first` would settle it | U18 |
| `minimal_ranks`, `has_minimal_ranks` have no `sharing=` | U15 |
| `T3Weights.stack` of different ranks gives numpy's message; `sum_stack_corewise` refuses axes that `sum_stack` takes; `from_t3svd` weights do not fit an open leg wider than its rank | small |
| A frontend `Union` of the two layers can state a property on one member only, and the check then skips the other layer, silently. A test that both members state the same properties would find it; one such case gave a wrong answer (`augmented_start`) | the checking tools |
| A second batch in one call has a `W` of its own, and its class name says otherwise (`newton_cg(val_batch=)`) | the type language |
| The fields of the backend's `LocalModel` are typed loosely; test doubles stand in for it | small |
| Masks given to the uniform orthogonalizations could be typed `~C`; the docstrings say "broadcastable" | small |

## Records not to plan from

- "Every public backend function calls the matcher"; automatic gauge checks (09 A11, A12): the matcher arc settled these
  its own way.
- "The typ.Any audit begins the matcher arc" (07 §8, 08 §2): it was left out of the arc and is item 1 here.
- The maintainer asked, in the cases that produced the tentative guidance, that his earlier rulings not be used as
  constraints ("relying on my earlier rulings as hard constraints defeats the purpose of what we are doing here",
  2026-12-20).

## Read first

`dev/units/annotations/GUIDANCE_tentative_what_a_signature_says.md`; `docs/type_patterns.md`; `docs/contributor/signature_style.md`;
`dev/archive/matcher_arc_2026-12-20/workshop_2026-12-14/OUTCOMES.md` (the decisions of the arc, in his words, dated);
`dev/archive/matcher_arc_2026-12-20/AUDIT_kept_looseness_2026-12-20.html`; `carried_over.md`.

## Questions for the maintainer that belong here

1. The masks of a stacked uniform corewise vector (item 4).
2. Items 12, 13, 16: confirm or revise.
