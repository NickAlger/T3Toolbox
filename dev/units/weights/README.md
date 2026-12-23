# U16. Weights and regularizers: the experimental folder

**Purpose.** Decide the rules of an experimental folder inside T3Toolbox and whether the edge weights and the
regularizers move there (backend only); then the weights' own open questions. A move, not a removal.

The maintainer's lean (simplification arc, 2026-12-08; "my thinking is"), not a decision: edge weights (`T3Weights`,
`T3FrameWeights`, the uniform twins) and regularizers are still research and should not be in the library proper. Firm
on the principle: data-space weights are structural, since fitting without weighting is non-functional; only diagonal
metrics are in view. U1 kept `Regularizer`, checks for it, and leaves it unscaled on a drawn batch.

**Kind of session.** A decision with the maintainer, then independent work. **Size:** medium. **Depends on:** nothing (U1 is done).

## Items

Sources: `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`; `LF` =
`dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`; `08`, `09` = files of `dev/archive/refactor_notes_2026-12-20/`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | T4: move `T3Weights`, `T3FrameWeights`, the uniform twins and the regularizers to an experimental folder; state the split (weights in the data space are structural; edge weights are the research part). Simplification question 2 also asks which optimizer features are unsettled | SR T4 | read | D then move |
| 2 | **DONE 2026-12-22 (U18).** Uniform weights have no `stack`, `unstack`, `reverse` (LF #18a, #108) | LF | ran | F |
| 3 | Reciprocal weights blow up after a lossless `t3svd` keeps a zero singular value; a guard `1/max(eps, σ)`: open research, deferred (LF #86, #90; 09 A19; in `carried_over.md`) | LF; 09 A19 | no | D (deferred) |
| 4 | The regularizer refuses a stacked point with a reason no longer true (`optimizers.py` near 608) (LF S12) | LF | read | message/D |
| 5 | The singular-value weights page draft (`howdoi_draft_weights_singular_values/`, this folder), waiting on the Grasedyck-Kramer ideas; its mathematics was not checked by the maintainer | `carried_over.md` | — | Doc (parked) |
| 6 | A Grasedyck-Kramer frame metric in a geometry; a `SingularValueRegularizer` | 08 §5c | — | parked feature |
| 7 | The weighted metric of tangents (`weighted_norm`, `weighted_inner`) does not gauge, so its value depends on the coordinates that represent the vector: 37307 and 160555 for one vector, where `MANIFOLD.norm` gauges first. State it, or fix it | U13 item 9 | ran | D |

## Records not to plan from

- That something has no consumer in the repository is not a reason to remove it: the library is general-purpose, for
  users who cannot be seen from here. The experimental folder is a move.

## Read first

`docs/weighting.md`; `docs/contributor/weighted_internals.md`; `carried_over.md`.

## Questions for the maintainer that belong here

1. The experimental folder's rules, and what moves into it (item 1).
