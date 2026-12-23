# Archived 2026-12-23: U13, gauges, closeness and tolerances

This folder is history: the unit's pages, moved here whole from `dev/units/numerical_checks/`. Nothing here is kept up to date. Done on 2026-12-22, on `matcher-arc`.

**Read first:** `README.md`, its section on what was decided and built. Where the rest went:

| Items | Where |
|---|---|
| 5 (the `U` store under `jit` against eager) | U14, `dev/archive/degenerate_points_2026-12-23/`, item 7 |
| 9 (weighted metrics do not gauge) | stated in the docstrings and `docs/weighting.md`: the weights are experimental |
| 12 (one line of docs on the same-frame guard) | U22, `dev/units/release_docs/`, item 9 |
| 14 (a float32 SVD that failed once) | guarded: `linalg._svd` falls back to double precision |
| The accuracy of `-` followed by `norm` | done in U8 |

What the checks mean today: `docs/numerical_contracts.md`, `docs/contributor/numerical_contract_catalog.md`.
