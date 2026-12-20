# Critique r3: docs/howdoi/weights.md

Guard: "ok" in all four check runs (t3toolbox env and tttt env, each against the branch and the
released export).

## Finding 7 (round 2), re-verified

The weighted norm uses the Grasedyck–Kramer weights: the reciprocal singular values, on the cores of
`z.t3svd()`. Setup is the page's (seed 0, the page's `x` and `y`). Results were identical in both
environments and on both exports:

| representation of `X` | lossless `t3svd()` | `t3svd(rtol=1e-10)` |
|---|---|---|
| `x` | 8.17071e-14 | 8.17071e-14 |
| `x.resize(..., (4, 6, 3), (1, 4, 3, 1))` | `LinAlgError` | 8.17071e-14 |
| `x + 0*y` | `LinAlgError` | 8.17071e-14 |
| `0.5*(x + x)` | 5.2e69 | 8.17071e-14 |

The revised text matches this. Line 222 says a zero-padded input gives zero singular values and
`x + x` gives round-off-small ones, and that the weighted norm then "raises or means nothing". The
advice to round with a tolerance first fixes every case. The qualified sentence at line 156 is true
as written. It is slightly stricter than needed, since `σ` and `sqrt(σ)` stay invariant even when
zeros are kept (round 2), but it says nothing false, so I am not raising it. The writer's choice to
state the `LinAlgError` in prose and not print it is reasonable.

## Anything else

The page grew by 3 lines (927 to 930). The changes are confined to the two passages. Every other
output is unchanged, and the guard confirms it.

VERDICT: SIGN OFF
