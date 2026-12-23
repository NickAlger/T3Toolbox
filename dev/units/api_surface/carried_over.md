# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/archive/engine_boundaries_2026-12-23/...`). The unit's `README.md` says what each
section bears on.

---

## What should be public: the maintainer's words and what was settled (2026-12-15)

_From `dev/archive/matcher_arc_2026-12-20/workshop_2026-12-14/OUTCOMES.md`, lines 259 to 303; now at `dev/archive/matcher_arc_2026-12-20/workshop_2026-12-14/OUTCOMES.md`._

**Note, 2026-12-20:** The list of plumbing that `API_SURFACE_AUDIT.md` points to is here.

##### Were the two undone narrowings over-reaches? (2026-12-15, open; to discuss at the next convenience)

He questions the undoing, not the narrowing. In his words: "xcat is a low level helper function, so it's use can be
fairly judged by use within the library (this is the case for everything in common.py). If no library
functionality uses xcat to join cores of different axes, we can safely disallow it." And the larger point:
"Historically we have been overly broad in what functions we make public, which is making these decisions more
difficult. At the next convenience, let's pause and think about this. Maybe we can close up some of the functions
that are not intended for the user."

- `xcat`'s four call sites (all in `t3_orthogonalization.py`) join Tucker cores with Tucker cores and TT cores with
  TT cores. So by his test it may refuse arrays with different numbers of axes. Not changed yet.
- B4a runs under the cautious instruction (an input that works and has a meaning is not refused); its lists are read
  again once the question of what is public is settled.

###### What should be public, continued (2026-12-15; being discussed, nothing changed)

- **No simple metric.** "I want to be very very careful to not let simple metric like 'used in an example' or
  'computes something with the library's objects' become the test for whether something should be part of the API
  surface. I expect this would exclude a huge amount of things which are useful to users." His example:
  `truncated_svd` is useful to users and stays user-facing.
- **The split he sees:** "computes something mathematical" against "is plumbing", a hard line, since broadly
  construed almost anything is mathematical ("after all, concatenation is a mathematical operation").
  `tt_boundary_is_open` and `require_open_or_size_one` seem internal to him; `tt_boundary_vector` is harder to say
  (a user closing a boundary has one case, and most of the function is validation, done at the seam anyway).
- Of the 90 backend functions that neither the user docs nor the frontend name (the engine's steps aside), reading
  each one's purpose puts about 22 as plumbing; most of the rest are mathematics.

**Settled (2026-12-15): three classes, not two.**

1. **Mathematics**: public. An input is judged by what it means.
2. **Tools for our conventions, where a user meets them**: public, and "arguably the most important tools for the user,
   since they can't lean on the mathematical meaning to figure out what to do." His examples: the `check_*` functions
   of `packing.py`; `partition_static`, `rebuild_static`. An input is judged by what a user could bring to it.
3. **Plumbing**: serves our conventions where a user never meets them. An input is judged by what the library passes.

"I agree with all of the plumbing calls in the table": in `common.py` `xcat`, `xappend`, `xprepend`, `ragged_scan`,
`numpy_scan`, `ragged_map`, `numpy_map`, `items_are_uniform`, `readonly_mask_copies`, `require_pads_cover`;
`tt_boundary_is_open`, `tt_boundary_vector`, `ut3_boundary_vector`; `require_open_or_size_one`,
`tt_require_open_or_size_one`, `require_left_orthogonality_kept`, `require_unstacked_for_regularizer`;
`normalize_max_ranks`, `tree_depth`, `get_first_leaf`, `trees_have_same_structure`, `tree_depth_of_tree_over_leaf`.
The sharing-label converters were in doubt and stay public. Read one function at a time; in doubt, public. Still to
settle: how plumbing is marked.

**Marking plumbing, settled (2026-12-15):** "Agreed; leave those functions out of `__all__`", and say so in the module's
docstring, as `sampling_steps.py` does.

---

## Question A10: what goes into the "reference" tier

_From `dev/refactor/09_DECISIONS.md`, lines 355 to 363; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

###### A10. What goes into the "reference" tier

**Background.** You ruled (VD 16) that the dense reference module `backend/sampling_definitions.py` stays public, in a
tier of its own, "reference": "This tier also becomes a place where [we] may add other reference code later." Open:
do `dense_probe`, `dense_apply` and `dense_entries` (public "in the same spirit", TD 9.7) move into it too? The
orchestrator advised creating the tier before P19 writes the sampling-variables page.

**If unanswered.** The tier is created with the module alone.
