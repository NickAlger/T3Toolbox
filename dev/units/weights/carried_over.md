# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/archive/engine_boundaries_2026-12-23/...`). The unit's `README.md` says what each
section bears on.

---

## The open design question: a guard on reciprocal weights (2026-12-04)

_From `dev/howdoi/LIBRARY_FINDINGS.md`, lines 744 to 775; now at `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`._

##### Open design question: a guard on reciprocal weights (recorded 2026-12-04; NOT in the promoted set)

`T3Weights.reciprocal()` is `1.0 / w` on every edge, and the uniform and frame-weight versions
(`ut3_reciprocal_weights`, `ufv_reciprocal_weights`) guard only the padding. Their docstrings say
the real slots are deliberately unprotected: a zero singular value gives `inf`, and clamping it
silently would hide a rank-deficient point. The consequence, found by the weights page's critic:
after a lossless `t3svd()` that keeps a zero singular value, the reciprocal weighted norm raises
`LinAlgError` (input padded with `resize`, or `x + 0*y`) or is off by an enormous factor
(`x + x`). The page shows this and tells the reader to round with a tolerance first.

Nick recalled the intended form as `1 / max(eps, sigma)`. That is not implemented. Candidates:

| Guard | At `sigma = 0` | Character |
|---|---|---|
| `1 / max(eps, sigma)` | `1 / eps` | a hard cap; the metric stays positive definite |
| `1 / sqrt(sigma^2 + eps^2)` | `1 / eps` | a smooth version of the same |
| `sigma / (sigma^2 + eps^2)` | `0` | Tikhonov; `backend/linalg.py::filtered_reciprocal` already computes it (used by `damped_pseudo_inverse` in the lift and tied-solve code), but it sends null directions to zero weight, which makes a metric singular |

**Nick's ruling (2026-12-04): record it as an open design question for now.** How to use
singular-value regularizers properly is still an open research question. The original
Grasedyck-Kramer paper has a very specific approach, for tensor completion inside a rank-adaptive
ALS scheme. Nick has ideas for making it work more generally, but that is a big task and low
priority at present. The `SingularValueRegularizer` remains deferred.

If a guard is added, `docs/howdoi/weights.md` will fail its drift guard where it shows the
blow-up, which is the prompt to update it.

Addition to item 92 (the gauge-scale surprise), measured 2026-12-04 over 20 seeds on both exports,
shape `(10, 11, 12)`: the difference `un - u` built in unsafe mode, with `un = u + eps * v`, fails
`is_gauged()` in 0 of 20 seeds at `eps = 1e-7`, 9 of 20 at `1e-8`, and 20 of 20 at `1e-9` and
`1e-10`. It is a false refusal in safe mode, not a wrong value.

---

## Question A19

_From `dev/refactor/09_DECISIONS.md`, lines 485 to 491; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

###### A19. A guard on reciprocal weights

`T3Weights.reciprocal()` computes `1/w` on every edge; the uniform versions guard only the padding. Candidates:
`1/max(eps, σ)` (your recollection of the intended form), `1/sqrt(σ² + eps²)`, or the Tikhonov form `σ/(σ² + eps²)`
(exists as `linalg.filtered_reciprocal`, but makes a metric singular). You: "record it as an open design question for
now"; it belongs with a revisit of the Grasedyck–Kramer ideas. If unanswered: as is.

---

## The singular-value weights draft

_From `dev/howdoi/drafts/README.md`, lines 17 to 22; now at `dev/archive/howdoi_pages_2026-12-05/drafts/README.md`._

- `weights_singular_values/weights_with_singular_values.md`: the weights page as signed off by
  its critic on 2026-12-04, before the singular-value material was removed at Nick's ruling. It
  has the sections "Singular values as weights" and "Use the frame the singular values belong
  to", the `from_t3svd` rows, and the finding that the reciprocal blows up when a lossless
  `t3svd()` keeps a zero singular value. To be mined when the Grasedyck-Kramer ideas are
  revisited; its mathematics has not been checked by Nick.
