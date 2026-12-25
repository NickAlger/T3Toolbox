# U21. How-do-I pages

**Purpose.** The task pages of `docs/howdoi/` ("How do I ...?"), each written once what it describes is settled. 21
pages exist; these are the ones not yet written.

**Kind of session.** A writer and a critic as independent work, then the maintainer's review; the fitting pages need
him in the loop (he called 14 and 17 "the two biggest; needs dedicated thought, with Nick in the loop", 2026-12-04).
**Size:** medium per wave. **Depends on:** the unit each page waits on (below).

## Pages

Numbers are those of the page ideas list (in `carried_over.md`, with the brainstorm and the agent surveys of
2026-12-04).

| Page | Waits on | Kind |
|---|---|---|
| 11 sample a T3 (entries, applies, probes); 16 sample derivatives (`order=`); one page or two is a question ("in principle merged ... but users may see them as different tasks; decide when we get there") | nothing: the sampling API exists on both layers | Doc |
| 15 contractions (a draft exists: `howdoi_draft_contractions/` in this folder, with what is owed on it in `carried_over_contractions_draft.md`: re-run it against the current API and add examples with unusual group lengths, a group of more than one axis and an empty group, the maintainer, 2026-12-04) | nothing (U5 closed 2026-12-25) | Doc |
| 12 fit a T3 to samples; 13 objective, gradient, Hessian products; 14 tune a fit | nothing (U12 for 14) | Doc |
| The fitting section of `shared_factors.md` ("fitting is a big reason to do the sharing", 2026-12-04) | nothing | Doc |
| 10, 17, 28 differentiation, assessed together; 17 "minimize my own objective over fixed-rank T3s" must be re-posed under the 2026-12-19 scope (the optimizers are for least-squares fitting of T3s) | nothing | D then Doc |
| 25 memory and cost: **written 2026-12-25**, `docs/howdoi/plans.md` ("How do I control the memory and speed of a fit?"). 26 own `jit` function on uniform T3s; 27 a backend function for numpy and jax; 29 batched SVD helpers (maybe a contributor page, not a how-do-I) | nothing (U10 closed 2026-12-25) | Doc |
| 32 upgrading between releases | U22 | Doc |
| Singular-value weights on `weights.md` | parked, with a draft (`dev/parked/README.md`) | Doc |
| 31 merged into 4 (a question) | — | D |

## Records not to plan from

- The order in the old how-do-I README ("after Part 1, before the matcher arc", "after Part 2"): replaced by the table
  above.
- "Packing per-mode vectors is owed on `ragged_uniform.md`": done.

## Read first

`docs/contributor/howdoi_pages.md` (the contributor page, validated on 2026-12-04; the maintainer: "add sparingly");
`docs/howdoi/index.md`; `carried_over.md`; the reviews of the written pages in
`dev/archive/howdoi_pages_2026-12-05/reviews/`.

## Questions for the maintainer that belong here

1. Pages 11 and 16: one page or two. Page 17: how to re-pose it. Page 31.
