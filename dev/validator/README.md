# dev/validator

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

A planning workspace (2026-12-03): a unified validator for the type information the signature comments carry.
**Read `PLAN.md`, then `DECISIONS.md`.** Nothing here is library
code, and nothing in `t3toolbox/`, `tests/` or `docs/` was changed by this work.

- `PLAN.md`: the plan (revision 2, carrying the maintainer's rulings). `PLAN_r1.md`: the first revision.
- `DECISIONS.md`: the maintainer's rulings, in his words. `FOR_THE_REFACTOR.md`: what they ask of the graded-messages refactor.
- `prototype/`: a working matcher (`shapespec.py`) and the runs the plan quotes.
- `survey/`: the nine reports the plan is built on (A to I) and their data.
- `tools/`, `experiments/`: the survey scripts, each with its saved output.

To rerun a demo: `PYTHONPATH=<repo root> <env python> dev/validator/prototype/demo_basic.py`.

Not part of the graded-messages refactor or the K arc (their decision 138 notes this session).

Where this arc sits in the order of the refactor, and what it waits on: `dev/refactor/08_ROADMAP.md`, section 2.
