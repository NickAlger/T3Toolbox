# dev/validator

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

The working notes of the matcher arc: one formal language for the types in signatures, a parser (`match_types`) that functions call on
their arguments, and tests that keep the types true.

**Read `STATUS.md` first** (where the arc stands and what is next), then `ANNOTATED_DESIGN.md` (the form the types have now, in annotations) and
`PLAN.md` (revision 3, approved on 2026-12-14; where it says "signature comment", read "annotation").

- Briefs of what is next: `RETURNS_BRIEF.md`, `B5_BRIEF.md`. Of what is built: `B1_BRIEF.md` to `B4_BRIEF.md`, `B4D_BRIEF.md`, `ANNOTATED_B_BRIEF.md`,
  `ANNOTATED_C_BRIEF.md`. The tools of the conversion: `annotate_files.py`, `annotated_missing.py`.
- `checkin4_2026-12-16.html`, `checkin3_2026-12-15.html`: the pages for the maintainer after B4 and B3.
- `checkin2_2026-12-15.html`: the page for the maintainer after Part A, with what its tools found;
  `a2_findings/report.md` and `a3_findings.md` are the findings in full; `A2_BRIEF.md` to `A4_BRIEF.md` the briefs.
- `checkin1_2026-12-14.html`: the page for the maintainer after stage A1. `A1_DESIGN.md`: the details A1 was built
  to. `demo_worked_examples.py` and `.out.txt`: the ten worked examples run on real objects; `measure_cost.py`.
- `PLAN.md`: the plan, for the orchestrator and the implementers. `WORKED_EXAMPLES.md`: ten functions walked
  through with the maintainer.
- `workshop_2026-12-14/`: `OUTCOMES.md`, the record of his decisions in that workshop; the two files of candidate
  examples.
- `scouting_2026-12-14/`: five reports on the library as it stood on 2026-12-14, and the probe behind the fifth.
- `fresh_look_2026-12-14.html` (second draft; `_r1` the first; `_detail` the second page): the briefs that led to
  the plan. The first draft's proposal, a sparing shape checker, was corrected by the maintainer.
- `PLAN_2026-12-03.md`, `PLAN_r1.md`, `DECISIONS.md`, `FOR_THE_REFACTOR.md`: the plan of 2026-12-03 and its
  rulings. Superseded as a plan; kept for the surveys and the reasoning. Several of those rulings stand (the plan's
  section 11 says which).
- `prototype/`: a working matcher of the older design (`shapespec.py`) and the duality lints' prototype; a
  reference for the solver and the messages, not a base to patch.
- `survey/`, `tools/`, `experiments/`: the surveys of 2026-12-03, their scripts and data. Their counts are of that
  date.

To rerun a demo: `PYTHONPATH=<repo root> <env python> dev/validator/prototype/demo_basic.py`.

Not part of the graded-messages refactor or the K arc (their decision 138 notes this session).

Where this arc sits in the order of the refactor, and what it waits on: `dev/refactor/08_ROADMAP.md`, section 2.
