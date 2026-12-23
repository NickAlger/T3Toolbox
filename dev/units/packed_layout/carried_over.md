# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/archive/engine_boundaries_2026-12-23/...`). The unit's `README.md` says what each
section bears on.

---

## Known soft spots of the data-space design (as of 2026-12-06)

_From `dev/refactor/04_DESIGN_data_space_and_packing.md`, lines 609 to 643; now at `dev/archive/refactor_notes_2026-12-20/04_DESIGN_data_space_and_packing.md`._

##### 6. Known soft spots

Each is held in full in `09_DECISIONS.md`.

1. to 3. (Withdrawn 2026-12-06 with the padding rules: the masking mechanism, the wording of G2 in the texts, the
   guidance page.)
4. **The size-1 principle was recorded as "ruled"** where Nick said he was "leaning towards" it. It also brought back a
   meaning for size-1 axes that the two-weight design had removed, and forced the "modes agree" rule.
5. **The error-type rule** (`TypeError` for a container, `ValueError` for a shape) was set layer-wide by the
   orchestrator (decision 85(c)), not the maintainer, and drove refusal tables of 150 to 388 rows. A Python float
   where one array is due is a `TypeError`, a number among a ragged sequence's members a `ValueError`; a reader may
   find these at odds.
6. **"Spell out the exact type"** was Nick's lean ("I lean towards option C"), recorded as a ruling, and extended by
   the orchestrator into "the type written is exactly true", attributed to him. It produced long annotations.
7. **G3's extended criterion** ("or the structural check of its arguments") came from the critic and the plan's
   writer; Nick called it "acceptable, but maybe we can deal with these by reconsidering the batch design". It split
   the metric and grew 16 helpers into 28 functions. Inside it: the entries faces kept without `order` (against the
   criterion), and `derivative_block_weight_to_taylor`, kept kind-free with a known silent misreading when an apply
   weight's shape coincides with a probe table.
8. **Refusals of inputs that worked** (K6, K7, by the orchestrator under "structural problems always error"): data at
   another jet shape in the rescalings, list members of a sample, a generator as a store, a number member on the
   oracle's sums; and the data checkers require a ragged sample even for apply and entries, where only `W` is read.
   These sit uneasily with "be generous in what you accept".
9. (Withdrawn 2026-12-06 with the padding rules: the `'w'` echo.)
10. **The Part 2 option to skip the engine's input masking** was premised on "canonical outputs everywhere". Nothing
    is promised about any output's padding now, so the option needs its own precondition.
11. **The local model's same-frame guard** is now partly structural (rank masks and shapes compared in every safety
    mode and under `jit`), which changes a released safety contract; `docs/numerical_contracts.md` and the contract
    catalog still call it numerical.
12. **Typing left open**: the `T3Tangent` that holds an `X*` ("for now"), and the audit's decisions 3 and 4 (where the
    corewise operations live; the name "Hessian"), pending since 2026-11-21.
13. **Two classes named `LeastSquaresBatch`.** Nick accepted the shared name explicitly; it forced module-qualified
    messages and `repr`s, and a refusal of the backend class at every frontend entry (the orchestrator's addition).
14. **The released extension protocol `aligned_augmented_frame`** now always takes `timing` and returns four elements, a
    G3 consequence; Nick was told, with no recorded answer.

---

## From the planned arc of graded boundary messages: the open right leg and "PackedTensors"

_From `dev/archive/engine_boundaries_2026-12-23/graded_boundary_messages.md`, lines 49 to 56; now at `dev/archive/engine_boundaries_2026-12-23/graded_boundary_messages.md`._

**Note, 2026-12-20:** Copied, not moved: the note stays in `dev/archive/engine_boundaries_2026-12-23/`.

##### What else belongs to this arc

| Item | State |
|---|---|
| **An open right leg on the uniform frontend's `probe`**, its transposes and Hessian products. It raises today, only because `PackedVectors` is `(d,) + lead + (N,)` with the mode axis last and the right leg comes after it. The ragged frontend and the uniform backend handle both legs | open |
| **"PackedTensors"** (the maintainer's idea, 2026-12-14, not thought through): per-site data that can carry axes after the mode axis. To settle: how the mode axis is located once axes may follow it (a static field, part of the compilation key); whether the trailing axes are the same for every site (a small generalization) or may be ragged too (then it is what a supercore with masks already is); which consumers accept trailing axes (a probe's result and seed) and which refuse them (the input vectors, a fit's data); the name (`PackedVectors` is in no release). It is also candidate T5 of `dev/simplification/README.md` | open; an interface change, to be worked through with the maintainer |
| **Fitting an open tensor.** The data space (packing, data preparation, fitting) carries no legs, and the oracle, the local model and the optimizers take no boundary arguments and work at boundary size 1. This is a limitation, not a precondition (`docs/tiers_and_preconditions.md`) | a capability of its own; not scheduled |
| **Sampling a piece of a base point.** The engine's store `G` and the apply value assume the piece contains the last site (question 4 of the note) | open |
