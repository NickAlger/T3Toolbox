# U20. CI, tests and tooling

**Purpose.** Small, specified fixes to CI, the test suite and the tools.

**Kind of session.** Independent work through a list. **Size:** small. **Depends on:** nothing.

## Items

Sources: `07`, `08`, `09` = files of `dev/archive/refactor_notes_2026-12-20/`; old HANDOFF =
`dev/archive/handoff_2026-12-20_pre-reorganisation.md`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | CI's page-doctest step stops at the first failing page (`.github/workflows/tests.yaml:81`) (09 A20, in `carried_over.md`) | 09 A20 | read | B |
| 2 | Sphinx `nitpicky` is off (about 80 dangling roles) | 08 §5f | no | B |
| 3 | `vmap` on jax 0.4.30 over validating classes (nice to have) | 08 §5f | no | B |
| 4 | The ~35 small loose ends of 07 §7 (test nits, messages, the `_by_old_order` adapter): verify each first, many are probably moot (whole in `carried_over.md`) | 07 §7 | no | I then B |
| 5 | The `tttt` floor environment (numpy 1.22 / jax 0.4.30) | 08 §5f | no | H |
| 6 | 251 lines over 120 columns since the backend move ("Part 3", the maintainer, 2026-12-06) | 08 §5g | no | B |
| 7 | Private `_unfold` / `_fold` misnamed; `TuckerTensorTrain.__mul__`'s unused `use_jax` (now overloads at 2157-2180) | 08 §5g | no | B |
| 8 | Parked (2026-12-07): shorter CI runs (keep installed packages and jax's compiled programs between runs; needs measuring; CI's cache has size limits); the measured reductions to optimizer tests, about 20 seconds (`dev/archive/process_2026-12-08/speed/data/optimizer_reductions.patch`) | old HANDOFF "Parked" | — | B (parked) |
| 9 | `tools/signature_comments.py` wrote into `dev/validator/`: done on 2026-12-20; its two reports now go to the git-ignored `tool_reports/` at the repository root | the reorganisation | ran | done |

The how-do-I guard in CI is U3's (item 16 there).

## Read first

`tools/run_gate.sh`; `.github/workflows/`; `docs/contributor/testing_strategy.md`; `carried_over.md`.

## Questions for the maintainer

None expected.
