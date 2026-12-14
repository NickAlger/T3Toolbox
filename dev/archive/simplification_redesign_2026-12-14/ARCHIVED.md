# Archived 2026-12-14: the redesign of frames, tangents and geometries

This folder is history. It is the record of the first candidate of the simplification arc (opened 2026-12-08): the
redesign of frame, base point, tangent, cotangent and geometry, designed 2026-12-09 to 12-12 and built in ten slices
on 2026-12-12 to 12-14. Nothing here is kept up to date. The library as it is now is described in `CLAUDE.md` and
`docs/`; what is still to do is in the live documents listed below.

**Paths.** These files were written under `dev/simplification/`. Where one says `dev/simplification/design/…`,
`redesign/…`, `docstring_trial/…`, `v1/…` or `design_point_frame_tangent.md`, read
`dev/archive/simplification_redesign_2026-12-14/…`. Four files they name moved elsewhere (table below). The two
survey rounds they cite (`survey/`, `survey2/`), `briefing.html` and `readability_by_area.html` are still in
`dev/simplification/`.

## What is here

| Path | What |
|---|---|
| `design/SPEC.md` | the specification, revision 5: the one document the build followed. **Its section 8 words the solver as CG preconditioned by the Riesz map, with one projection per iteration; that was reversed on 2026-12-13** (plain CG on the sandwiched system, two projections) |
| `design/PLAN.html` | the plan for the maintainer: the ten slices, the risks, every decision with its date |
| `design/build_notes.md` | the record of the build, slice by slice: what changed for a user, the checks, every call with its alternative, what was noticed and left |
| `design/BUILD_REPORT.html` | the check-in after slice 8: the wrong answers fixed, the calls of slices 2 to 8, the questions for slices 9 and 10 |
| `design/FINAL_REPORT.html` | the report at the end of the build |
| `design/PRINCIPLES.html` | the proposal for the guidance in `CLAUDE.md` and the docs, as the maintainer read it. It says "layer" for what is now "tier", and its last section (two working habits) was declined |
| `design/lanes/`, `design/engine_graph/` | maps of the code made before the build, for a layout that was replaced; their scripts call names that no longer exist |
| `design_point_frame_tangent.md` | the decision record of the design sessions, 2026-12-08 to 12-12, with the reason for each |
| `redesign/` | the redesign proposal of 2026-12-11 (`REDESIGN.md`, `REPORT.html`) on the principle "layouts are algebraic, requirements are analytic", merged into the specification; its evidence in `scout/` |
| `docstring_trial/` | two trial runs of the docstring guidelines on three functions |
| `v1/` | the arc's first report, superseded by `dev/simplification/briefing.html` and written against an aim the maintainer corrected. Its ids S1 to S29 are mapped to the later ones in `dev/simplification/README.md` |
| `sampling_variable_types.html` | a review page whose three questions are answered and built (`docs/sampling_variables.md`) |
| `CLOSEOUT_PLAN.html` | the plan for this close-out, as the maintainer approved it |

## What moved out, and where

| Was | Now |
|---|---|
| `design/DOCSTRING_GUIDELINES.md` | `docs/contributor/docstring_guidelines.md` (the maintainer's decision: it is the library's guidance now) |
| `design/SEGMENTS_AND_ENVIRONMENTS.md`, `design/SEGMENT_VIEW.html`, `redesign/scout/S3_check.py` | `dev/graded_boundary_messages/` |
| `design/IDEA_open_leg_leaves_for_part2.md` | `dev/refactor/IDEA_open_leg_leaves_for_part2.md` |

## Where what was not done went

| What | Where |
|---|---|
| Every changelog item of the ten slices; the wrong answers fixed; the upgrade note; the stale pages | `dev/refactor/P19_owed_by_the_redesign.md` |
| The graded boundary messages ("tier 3"), the default environment, an open right leg on the uniform probe, "PackedTensors", the small boundary leftovers | `dev/graded_boundary_messages/README.md` |
| The costs accepted without measuring; open legs as sample axes | `dev/refactor/IDEA_open_leg_leaves_for_part2.md` |
| Wrong answers and false statements still open | `dev/howdoi/LIBRARY_FINDINGS.md`, the section dated 2026-12-14 |
| What the redesign left in the code; the other candidates of the arc; the `allclose` audit; the maintainer's open questions | `dev/simplification/README.md` |
| Old names to new | `dev/names_after_the_redesign.md` |

## Words

"Tier 1, 2, 3" in these files are the stages of the boundary work (open legs; vectors; graded messages). In the
library's documents "tier" means one of the five steps of structure (`docs/tiers_and_preconditions.md`), which these
files, where they mention them at all, call "layers". "Algebraic versus analytic" was the working name of the
principle; its final wording is in `CLAUDE.md`, "Objects, tiers and preconditions".
