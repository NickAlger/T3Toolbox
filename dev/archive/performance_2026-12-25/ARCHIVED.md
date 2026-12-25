# Archived 2026-12-25: U5, U6 and U10, the performance arc

This folder is history: the pages of three units that were one body of work (the maintainer, 2026-12-22: "the decisions
made in U5 will inform what we can do in U10, and things we may want to do in U10 might require U5 work"), moved here
whole from `dev/units/performance_options/`, `dev/units/contractions/` and `dev/units/benchmark/`. Nothing here is kept
up to date. Built with the maintainer from 2026-12-23 to 2026-12-25, on `graded-messages`. Links inside to
`dev/units/performance_options/...` are now this folder; the unit pages are in `unit_pages/`.

**Read first:** `REPORT_2026-12-25.html`, the closing page for the maintainer (what was asked and built, what it bought,
the faults fixed, decisions he might have made differently, what was left). Then `PLAN.md`: its first section is the
closed state, and the rest is the record, with every decision in the maintainer's words. The two earlier pages for him
are `REPORT_2026-12-24.html` (the first slices) and `REPORT_2026-12-24_evening.html` (the first GPU run).

**What it is:** the settings of the sampling engine and the fitting loop that change time and memory and not the
mathematical function, how a user sets them (`Plan`), and how to choose their values (`plan_within`,
`measured_plan`). Each setting rests on a law of the engine: every reduction over samples is a plain sum and nothing
couples two samples (chunks, devices); contraction is associative (which pair first); jets are bilinear (loop or scan);
the per-site maps are independent (sites at once); a variable is a function of its inputs (what a model holds).

| In this folder | What |
|---|---|
| `design_session_2026-12/` | the design session and its battery on four A100 (2026-12-24, about 5,000 cases): `findings.html` (B1 to B20), the first draft, the harness (a prototype's, not the library's), raw results |
| `gpu_validation_2026-12-24/` | the built settings run on four A100 for the first time: `RESULTS.md`, scripts, raw results |
| `gpu_closing_2026-12-25/` | the closing measurements on four A100: `RESULTS.md`, scripts, raw results |
| `layers_check_2026-12-24/` | the question "why ragged reached 0.70 where uniform reached 0.97": scripts and results |
| `compile_ledger_2026-12-25/` | scripts that count compiles of a fit by where they come from, and the GPU script of `measured_plan` |
| `IDEA_traced_masks_for_part2.md`, `jit_recompile_scout.md` | the older notes on traced masks; the maintainer is planning that arc himself |
| `unit_pages/` | the three units' pages as they stood, and U10's `carried_over.md` |

What lives elsewhere now:

| What | Where |
|---|---|
| The settings, for users | `docs/howdoi/plans.md`; `docs/fitting_and_optimization.md`, sections 2.5 to 2.8 and 4.6; `docs/sampling_variables.md` ("Many samples", "On jax a call is one compiled program"); `docs/howdoi/gpu.md` |
| The order of contractions | `docs/grouped_contractions.md`; `docs/contributor/contractions_internals.md`, section 6 |
| Ragged against uniform, measured | `docs/howdoi/ragged_uniform.md` |
| What changed for a user | `CHANGELOG.md`, "Unreleased" |
| The tests | `tests/test_samples_in_sequence.py`, `test_plan.py`, `test_plan_within.py`, `test_measured_plan.py`, `test_sampling_first_pairs.py`, `test_sampling_settings.py`, `test_samples_on_devices.py`, `test_reduced_float32.py`, `test_static_partition.py`, `backend/test_retraction_scale.py`, and cases in `test_dispatch.py` |
| What was left open | U24, `dev/units/performance_followups/README.md` |

## How the items ended

**U10, performance options** (`unit_pages/U10_performance_options_README.md`):

| Items | Outcome |
|---|---|
| 1 | built: `Plan`, `batch.chunked(B)`, `chunk_ndim`, `plan_within`, `measured_plan`. The padded last chunk is zero samples |
| 2 | built: `first_pairs` (default: the smallest intermediate, on both backends), and `measured_plan(pairs=True)`, its default by the maintainer's decision. A different default pair on jax for an apply's sweep steps: U24, C1 |
| 3 | built: `Plan(mesh=)`, 3.98 and 4.21 times per Hessian product on four GPUs. Minibatch draws from a split batch: U12, item 18. A helper to place a batch: U24, C4 |
| 4 | `over_orders` is a setting. The optimizers' part (trial-point policies, several MC-SGD steps in one program): U12, items 16 and 17. The engine's part (order 0 as a jet, input masking, `optimize='greedy'`): U24, C7 |
| 5, 10 | traced masks and mask values in a type pattern: not built here. The maintainer is planning that arc (`dev/unbundled_masks_recon/`, his folder) |
| 6 | built: `sites_at_once` |
| 7 | the tests exist (a setting gives the plain call's values; memory against XLA's figure; no reference cycle: `test_static_partition.py`, after a cycle was found on a GPU). Test-time costs: U24, C9 |
| 8 | untouched: U24, A6 |
| 9 | untouched, and the function changed since: U24, C8 |
| 11 | open legs: U11, item 0 (`dev/units/packed_layout/`), with its note |
| 12 | "exact mode recomputing `nu_L`" is answered by `Plan.hold` and `recomputed_names`; the rest: U24, C6 |

**U5, the contraction interpreters** (`unit_pages/U5_contractions_README.md`):

| Items | Outcome |
|---|---|
| 1, 3 | built 2026-12-24: three operands are two pairwise contractions on an explicit path, the pair by rule or given (`contract(first=)`, `jet_contract(first_pairs=)`); the suite's one expected failure is gone; `_grouped_einsum` removed |
| 2, 7 | the layout of `contractions.py` and an internals section for `jet_contract`: U17, items 16 and 17 |
| 4, 5, 6 | untouched: U24, A7 |
| 8 | the how-do-I draft: U21, with the draft folder (`dev/units/howdoi/howdoi_draft_contractions/`) |

**U6, a benchmark against 2026.5.0** (`unit_pages/U6_benchmark_README.md`):

| Items | Outcome |
|---|---|
| 1 | not run, by the maintainer's word at the opening of the design session; replaced by measurements of the library against itself on GPUs |
| 2 | a record |
| 3 | T3Polynomial's migration: not work in this repository; U24, B5 |
| 4 | order 0 as a jet, never measured at scale: U24, C7 |
| 5 | answered: memory (`plan_within` against real peaks), chunking, and compiling's share of a fit (70 to 80% of small and medium ladders before, 56 to 70 compiles a ladder now). Left: `sharing=` at scale, a zero block weight: U24, B4 |

## Found on the way and fixed

The retraction's loss of accuracy with the norm of the tensor (`cf6565cd0`); a ragged fit with exactly six modes
(`4b17aa2e5`); norms taken by squaring, out of range at extreme sizes (`8c4190c15`, `29ef556f4`, `99b8618ed`,
`5c8a59628`); `plan_within` returning a chunk of one sample, and a batch held twice on the device (`70e753ca1`); a
finished model's arrays not freed under `use_jit` (`48cc846c7`); tests that relied on the exact path of an
optimization (`762951a63`, `3fe650f40`). Also decided on the way: weights that depend on the sample were removed
(`a0bbec9ff`), `at_once` became `chunk_ndim` (`0d5ff1e6e`), the first trust radius is 1.1 times the Cauchy length
(`639002523`).
