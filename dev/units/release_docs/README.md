# U22. Release documentation (P19)

**Purpose.** The record of the branch for a 2026.5.0 user: CHANGELOG entries, the upgrade notes ("Upgrading from
2026.5.0"), and the pages rewritten to the new architecture. Late: after the units that change the interface (U1, U2,
U8 at least), or it is written twice. Statements false today are corrected earlier, in U3.

**Words.** "P19" is the name of this slice in the sampling refactor's plan (Part 1's last slice, the documentation).

**Kind of session.** With the maintainer (prose, names, conventions). **Size:** large. **Depends on:** every
interface-changing unit. **Waiting on it:** U23 (release), how-do-I page 32 (U21).

## In this folder

`P19_owed_by_the_redesign.md`: what the redesign of frames and tangents owes this unit (changelog items of its ten
slices, wrong answers fixed, stale pages). Its §3, the upgrade note for custom geometries and oracles, is overturned by
U1's decision (done 2026-12-21) and is to be rewritten (item 7). `carried_over.md`: the P19 checklist (old 07 §6, whole), what the seed
route and P17 left (07 §3-§4), and questions A4, A6, A7.

## Items

Sources: `07`, `08`, `09` = files of `dev/archive/refactor_notes_2026-12-20/`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | The P19 checklist: CHANGELOG 6.1-6.4 (Part 1, jets, the data metric, packing; "Unreleased" holds only `from_t3`, the matcher arc and the augmented start); upgrade notes 6.5 ("Upgrading from 2026.5.0" is absent from `docs/release_notes.md`); page rewrites 6.6-6.12; new material: a `.tex` note on the sampling variables, `examples/tour_sampling_variables.py`, `examples/fit_badly_scaled_data.py`, `docs/paper_to_code.md`, a doctest per function of the dense reference, generated dependency diagrams. Census numbers of 2026-12-05 to redo; the lines left from 07 §3-§4 | 07 §6, §3-§4 | read (what exists) | Doc |
| 2 | What the redesign owes: changelog items of its ten slices (boundary arguments on ~35 functions, `sum_stack` a direct sum, a base point is frame and centers, coordinates, `T3Cotangent`, the corewise classes, one geometry per kind), wrong answers fixed, stale pages (`docs/frame_variations.md`), reviewers' observations | `P19_owed_by_the_redesign.md` | read | Doc |
| 3 | The sampling-variable grammar `<letter>[_<basis>][_tilde][_dot]` is not yet in public docs (P19 item 43); it is stated in the dense reference module's docstring. It deliberately differs from the T4S paper, which is not the standard for names | the dense reference docstring | — | Doc |
| 4 | Confirm changes made without the maintainer (`flat_draw(batch, batch_size)`, the same-frame guard structural, an untied frame refused by a shared geometry, entries index refusals, ...): re-list first, several are moot (09 A6) | 09 A6 | no | D |
| 5 | Docs-side items of 08 §5g not taken by U3 (08 §5 is whole in `dev/archive/docs_bugs_ci_2026-12-21/bugs/carried_over.md`) | 08 §5g | no | Doc |
| 6 | 09 A4: the packing arc's decisions never put to the maintainer. By default (a): 09 is the record; what is not quoted as his is revisable without ceremony | 09 A4 | — | (record) |
| 7 | What U1 owes: the upgrade notes for `newton_cg(geometry, batch, x0)`, the three batch classes, a draw returning `(batch, gamma)`, `augmented_start` before `newton_cg`, and no user-written geometry, oracle or batch (rewriting `P19_owed_by_the_redesign.md` §3); the dry port's table of old call against new is a draft (`dev/archive/fitting_layers_2026-12-21/dry_port/NOTES.md`). The CHANGELOG has the entries. `carried_over.md` still names `LeastSquaresBatch` and `LeastSquaresOracle`, which are gone | U1 | — | Doc |
| 8 | The README's "How do I ...?" section, once the pages are on `main` (text: `dev/archive/docs_bugs_ci_2026-12-21/docs_corrections/howdoi_wiring/README.md`, step 7) | U3 | — | Doc |
| 9 | The local model's same-frame guard is partly structural (compared in every mode and under `jit`), while `docs/numerical_contracts.md` and the catalog call it numerical: one line in each | U13, item 12 | no | Doc |
| 10 | The `#` comments in signatures are not on the documentation pages where a signature has a `Spec` (`verbatim_signature` in `docs/conf.py` returns nothing for those, and the page is built from the parsed code, which has no comments). Facts stand only there, across the library: `masks  # the point's; required; None: every slot is real`. An idea: append each argument's comment to its description, after the type, and the return's to the return. `help()` cannot show them | the unbundling of the uniform masks, 2026-12-27 | read | Doc |

## Records not to plan from

- The upgrade note for custom oracles and geometries (09 A7; 03 §5; `P19_owed_by_the_redesign.md` §3): overturned
  2026-12-19.
- "T3Tangent holds cotangents too"; "T3Frame.to_t3 reads (D, R)" (08 §5c; 04 §6; 09 A18): `T3Cotangent` exists; a point
  is a frame and centers.
- Part B of `09_DECISIONS.md` (decisions recorded firmer than given, readings never confirmed): a caution list, not
  decisions.

## Read first

`P19_owed_by_the_redesign.md`; `carried_over.md`; `CHANGELOG.md`; `docs/release_notes.md`;
`dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md` Part B.

## Questions for the maintainer that belong here

1. 09 A6's list, once re-listed.
