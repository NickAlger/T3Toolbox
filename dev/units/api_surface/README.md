# U19. The API surface and names

**Purpose.** Function by function, which public names are mathematics, which help a user with the library's
conventions, and which are plumbing; with the naming questions that reach the whole surface. Asked for by the
maintainer on 2026-12-15. Late: after the units that change the interface.

The maintainer's three classes (settled 2026-12-15): mathematics, public; tools for the library's conventions where a
user meets them, public ("arguably the most important tools for the user, since they can't lean on the mathematical
meaning to figure out what to do"); plumbing, left out of `__all__` and said so in the module's docstring. "I want to be
very very careful to not let simple metric like 'used in an example' or 'computes something with the library's
objects' become the test for whether something should be part of the API surface." Read one function at a time; in
doubt, public. His words and the plumbing list agreed then are in `carried_over.md`.

**Kind of session.** With the maintainer throughout. **Size:** large. **Depends on:** U2 and most building.

## Items

Sources: `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`; `09`, `08` = files of
`dev/archive/refactor_notes_2026-12-20/`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | The audit: about 450 backend functions and the frontend unread. Its question 2 is partly answered: the `check_*` tools and `partition_static` are named in `docs/howdoi/outside_tools.md`, `ragged_uniform.md` and `fitting_and_optimization.md` | `API_SURFACE_AUDIT.md` (this folder) | not started | D |
| 2 | The prefixes `fv_`, `ufv_`, `tv_`, `utv_` and the aliases `bvf`, `ubvf` no longer spell their words ("frame, coordinates"); about 150 functions; not asked | SR "What the redesign left" | read | D (naming) |
| 3 | What goes in the "reference" tier (`dense_probe` and others) (09 A10, in `carried_over.md`) | 09 A10 | partly | D |
| 4 | A public reader of the engine's names | 08 §5c | — | D |
| 5 | `ut3_corewise_frame` and `ut3svd_supercores(squash_tails_first=True)`'s default branch are unused by the library: no action (kept); listed so the audit sees them | SR | no | — |
| 6 | Whether low-level helpers such as `xcat` may be narrowed by what the library itself does with them (the maintainer, 2026-12-15: "xcat is a low level helper function, so it's use can be fairly judged by use within the library"; "Maybe we can close up some of the functions that are not intended for the user"). `xcat` has since been narrowed | `carried_over.md` | read | D |
| 7 | Uniform `orthogonalize_relative_to_tucker_core` / `_tt_core`: only the ragged layer has them. The uniform layer need not have everything the ragged one has (`docs/contributor/uniform_polymorphism.md`) | U8, item 6 (LF #74) | ran | D |
| 8 | `concatenate` joins chains on `TuckerTensorTrain` and is a direct sum on the experimental weights | U8, item 4 | read | D (naming) |
| 9 | No uniform partial `sum(axis=)`; tangents have no `sum`; no helper to weight one mode's index | U18, item 7 | ran | D |
| 10 | No uniform `share` or `continuation_ranks`; to add only if the uniform layer does them better | U18, item 8 | ran | D |
| 11 | No random constructor takes a `seed` or `rng`; jax draws come from numpy. A small design of its own | U18, item 11 | ran | D then B |

## Read first

`API_SURFACE_AUDIT.md`; `carried_over.md`; `docs/naming_conventions.md`; `docs/glossary.md`.

## Questions for the maintainer that belong here

1. The audit itself, function by function; the prefixes (item 2); the reference tier (item 3).
