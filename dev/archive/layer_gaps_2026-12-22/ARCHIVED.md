# Archived 2026-12-23: U18, gaps between the layers, and conveniences

This folder is history: the unit's pages, moved here whole from `dev/units/layer_gaps/`. Nothing here is kept up to date. Built on 2026-12-22, on `matcher-arc`; the triage with the maintainer is `triage_2026-12-22.html`.

**Read first:** `README.md`, its section on what was decided and built. Where the rest went:

| Items | Where |
|---|---|
| 7 (uniform sums over some modes), 8 (uniform `share`, `continuation_ranks`), 11 (seeds) | U19, `dev/units/api_surface/`, items 9 to 11 |
| 15, 16 (fits to derivative data) | U12, `dev/units/optimizers/`, items 13 and 14 |
| 18 (the accuracy of `(x - y).norm()`) | done in U8: `x - y` evens out the scale of the cores first |
| 19, 21 (stacks of corewise vectors; stacking stacked frames) | `dev/parked/README.md` |

The rule it left, that the uniform layer need not have everything the ragged one has: `docs/contributor/uniform_polymorphism.md`.
