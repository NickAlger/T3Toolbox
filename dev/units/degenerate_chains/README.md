# U14. Rank 0, `d = 1` and non-minimal points

**Purpose.** One ruling (is a rank-0 edge legal everywhere; do chains of length 0 and 1 go through the general
formulas), then the degenerate cases fixed to follow it. The maintainer's firm goal: degenerate points are handled
correctly (numerical rank below structural rank, non-minimal structural rank, boundary bonds not 1; rank continuation
warm-starts at the degenerate point with no jitter).

**Goes with U8** (the maintainer, 2026-12-22): "whether d=1 (or even d=0) make sense is connected to how the T3s are seen in their environments".

**Kind of session.** A ruling with the maintainer, then independent work through a list. **Size:** medium. **Depends
on:** nothing.

## Items

Sources: `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`; `LF` =
`dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | T3: rank 0, `d = 1` and empty chains through the general formulas; the `d == 1` branch at `t3_linalg.py:1118`; `utv_to_ut3` refuses `d < 2`; the branches inside `tv_to_t3`. Whether rank 0 is legal everywhere is the maintainer's open question (simplification question 1) | SR T3 | ran / read | D then B |
| 2 | `truncated_svd` floors the rank at 1: a ragged rank-0 cap gives `(1,1,1,1)`, the uniform `[1,0,0,0]` (LF S2) | LF | ran | F after D |
| 3 | `MANIFOLD.base_point` fails on a rank-0 uniform T3 (`ValueError: all input arrays must have the same shape`); the ragged zero point works and gives ranks (0,0,0). Reproduced with `from_t3(zeros((4,5,6),(0,0,0),(1,0,0,1)), N=6)`. The docs' uniform recipe for a reference at the zero point goes near this case | found at the end of the matcher arc, not written before | ran | F (cause unknown: I first) |
| 4 | `from_canonical` gives boundary ranks equal to the CP rank (#38); a rank-0 `zeros` reports non-minimal (#64); `has_numerically_minimal_ranks` is `True` on zeros (#80) | LF | ran | F/D |
| 5 | `MANIFOLD.retract` at a non-minimal point returns Tucker ranks that are neither the frame's nor minimal (LF #58) | LF | ran | D/F |
| 6 | The uniform tangent at `d = 1` is not implemented (the maintainer's ruling); the message says little (LF S15) | LF | read `utv_operations.py:373` | message |

## Read first

`docs/tiers_and_preconditions.md` (minimal rank is a precondition of nothing); `docs/t3svd_minimal_ranks.md`;
`dev/archive/simplification_surveys_2026-12-08/survey2/R10_deviations.md` §2.1, §3.1, §3.12 (old names).

## Questions for the maintainer that belong here

1. Is a rank-0 edge legal everywhere, and do `d = 0, 1` chains go through the general formulas (item 1)?
