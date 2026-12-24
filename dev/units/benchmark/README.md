# U6. A benchmark against 2026.5.0 at scale

> **2026-12-24: replaced.** The maintainer dropped the comparison with 2026.5.0 ("we are not going back to the old
> design"). What was done instead: a measuring harness and a battery on synthetic problems on four A100s, in
> `dev/units/performance_options/design_session_2026-12/` (`findings.html`, `harness/`). Item 5 below (memory, the
> compile share of a jitted fit) is answered there; item 3 (T3Polynomial on the branch) is unchanged.

**Purpose.** Measured ground for every "no loss of performance" claim of the work since 2026.5.0 (the sampling engine,
jets, the redesign), on CPU and GPU, with T3Polynomial (the main known consumer) running on the branch. The
maintainer's rule: architecture is not settled by small CPU tests.

**One chunk of work with U5, U6 and U10** (the maintainer, 2026-12-22): the decisions of U5 inform what U10 can do, and U10 may need work in U5.

**Kind of session.** Independent investigation. **Size:** medium. **Depends on:** nothing (U1's dry port of
T3Polynomial ran on 2026-12-21). **Waiting on it:** open legs (U10, item 11), U10
(performance options).

## Items

Sources: `08` = `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`, §4 whole in
`dev/units/performance_options/carried_over.md`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | The benchmark against 2026.5.0; the old benchmark scripts run only on a `v2026.5.0` checkout; a GPU machine | 08 §4 (item 8 of Part 2) | read | I |
| 2 | The lessons of the uniform CPU cost attribution (2026-08-26), copied into 08 §4d item 36; the full note is `dev/archive/uniform_cpu_cost_attribution_2026-08-26.md` | 08 §4d | a record | — |
| 3 | T3Polynomial's migration to the branch (the consumer's side of the benchmark) | 08 §5h | no | I |
| 4 | The engine's measured slowdown at scale (2 to 6 times, 2026-11-21) and the condition the maintainer set for order 0 as the one-coefficient case of jets ("only if order 0 loses no performance"), never measured at scale | `dev/archive/refactor_notes_2026-12-20/03_DESIGN_sampling.md` §8 item 11 | no | I |
| 5 | What the dry ports did not measure: memory (a per-sample weight as a full weight; the Darcy sizes on `uniform_jax`, now without chunking); a block of weight exactly 0 at `J = degree`; `sharing=`; how much of `uniform_jax`'s time is compilation (2 to 3 times slower than ragged on CPU at the toy size) | U1, the dry ports' "Not done" | no | I |

## Records not to plan from

- The dry port of 2026-12-08: its script uses removed options. The one that runs is `dev/archive/fitting_layers_2026-12-21/dry_port/`.

## Read first

08 §4 in `dev/units/performance_options/carried_over.md`; `dev/archive/fitting_layers_2026-12-21/dry_port/NOTES.md` and `dev/archive/dry_port_t3polynomial_2026-12-08/NOTES.md`;
`dev/archive/uniform_cpu_cost_attribution_2026-08-26.md`.

## Questions for the maintainer

1. Which machines and problem sizes count as "at scale".
