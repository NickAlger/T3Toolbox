# U10. Performance options: the plan, chunking, sharding, traced masks, tuning

> **2026-12-24: read `PLAN.md` first.** The design session with the maintainer happened on 2026-12-23 and 24, with a
> battery of measurements on four GPUs. `PLAN.md` says what is settled and what is being built, slice by slice;
> `design_session_2026-12/` is the evidence. The page below is the unit as it stood on 2026-12-20: its items are
> inputs to that plan, and several are answered or changed by it (a hold list per scan level, the plan living on
> `LocalModel`, chunk sizes per operation, U6 as a precondition). Traced masks and the padded rank ladder (items 5 and
> the notes beside it) are a later arc of their own, by the maintainer's word.

**Purpose.** The framework that gives users control over memory and speed, with good defaults: the original aim of
the sampling refactor's "Part 2". 2026.5.0's `chunk_size` has no replacement today; the sample stack is not sharded
over devices; a change of uniform ranks recompiles.

**The maintainer's larger intentions (2026-12-20), in his words:** "For the performance chain, I have larger
intentions than what is listed; we can address that when we get there. For example, contraction orderings are in-scope
for control by the user and will be tunable. Another big part of this unit of work will be a measurement tool which
automatically tunes the options based on measurements." The items below are what the notes hold; the scope is his to
set when the unit starts.

**One chunk of work with U5, U6 and U10** (the maintainer, 2026-12-22): the decisions of U5 inform what U10 can do, and U10 may need work in U5.

**Kind of session.** Interactive design with the maintainer ("hooks and defaults"), then independent work. **Size:**
large. **Depends on:** U6 (measurements); U7 is settled (nothing is promised about padding); U9's design, for the sites option, is done.
**Waiting on it:** the performance how-do-I pages (U21).

## In this folder

`carried_over.md` holds the only inventory of Part 2 (old roadmap §4, whole, shared with U5, U6 and U9), question A15
(the Part 2 design decisions), the sharding plan's goal and questions, and what Part 1 deliberately left out.
`IDEA_traced_masks_for_part2.md` and `jit_recompile_scout.md` are the notes on traced masks.

## Items

Sources: `08`, `09` = files of `dev/archive/refactor_notes_2026-12-20/`; `LF` =
`dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`; `M/` = `dev/archive/matcher_arc_2026-12-20/`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | A plan object and sample chunking. Firm (2026-11-14): no executor; chunking is a `scan` over a sample-stack axis inside the compiled program; the user pads and reshapes. Open: the plan's form, where it lives (09 A15.4), sizing helpers, `measure`, a padded last chunk | 08 §4; 09 A15 | grep: no chunking in the code | D then B |
| 2 | Contraction orderings controllable and tunable by the user (the maintainer, 2026-12-20); a measurement tool that tunes the options automatically (the same) | answers of 2026-12-20 | — | D |
| 3 | Sharding the sample stack over devices (`shard_map`, `psum` at reductions over `W`); three scope questions. The old design was written for deleted code | `dev/archive/sharded_fitting_plan_2026-07-17_stale.md` (goal in `carried_over.md`) | goal live, design stale | D |
| 4 | Defaults decided in principle and not built: trial-point policies (b) and (c); the name `over_orders`; order 0 as a jet; skipping the engine's input masking (its premise has been false since 2026-12-06: nothing is promised about padding); several MC-SGD steps in one program; `optimize='greedy'` in the dense reference (`sampling_definitions.py` 515-516) | 09 A15 rows 3, 5, 8-12, 14 | partly read | D |
| 5 | Traced masks: no recompile when uniform ranks change. Masks are host numpy booleans by rule today, which a traced mask must revisit. Sampling functions first, so Newton-CG's CG loop compiles once | `IDEA_traced_masks_for_part2.md`; `jit_recompile_scout.md`; 08 §4e | — | D |
| 6 | Sites scanned or vectorized as a user option (the maintainer, 2026-12-11; no written plan); today's sequential scan over sites is temporary, so engine drivers stay regular per term. U9 is done; a sweep now has one entry per site | 08 §4 | — | D then B |
| 7 | The tests the plan design called for (the plan does not change results; memory affine in chunk size; no reference cycles); test-time costs (`tests/test_dispatch.py`'s `jet_contract` jit test, about a minute) | 08 §4 | no | B |
| 8 | Under `jit`, a traced rank cap gives "iteration over a 0-d array"; `rtol` a raw `ConcretizationTypeError`; the uniform `t3svd` has no `rtol` (LF #50) | LF | ran | message + F |
| 9 | `corewise_stack_norm` speed | 08 §5d | no | I |
| 10 | Mask values in a type pattern (waits on traced masks) | `M/PLAN.md` §10 | — | D |
| 11 | Open legs: as extra sample axes (today: the engine widens `W`, so every sweep costs a factor `r0 * rd`) or as a leg letter in each step's string; how the leaves broadcast. Waits for U6's measurements. The messages of U9 do not touch the step strings, so this stands alone | U9, item 2; `IDEA_open_leg_leaves_for_part2.md` (this folder) | read | D (needs U6) |
| 12 | Engine efficiencies, against U6: Gauss-Newton product fusion for probes; cheaper rules (`nu` through `L`; `nu_tilde` as residual times `nu`); choosing a route by what is held; exact mode recomputing `nu_L` at each `Kp`; the entries scatter `np.add.at`; zero slots of affine jets; a scan over several jet axes | U9, item 9; 08 §4 | partly read | I then B |

## Records not to plan from

- The consumer acceptance list in 08 §4 (old `newton_cg(padded_from=)`).
- "The plan object lives on `LocalModel`" (08 §4; 09 A15.4): U1 moved `LocalModel` to `backend/optimization/fitting.py`; re-derive.
- `sharded_fitting_plan`'s design (written for `SamplingKind`).
- 09 Part B's "designs recorded as agreed" (RD 1, RD 8): proposals, not decisions.

## Read first

`carried_over.md` (08 §4 against today's code; 09 A15; the sharding goal); `IDEA_traced_masks_for_part2.md`;
`dev/archive/graded_messages_2026-12-05/` (`EXECUTION_PLANS.md`, `EVALUATOR.md`, `TARGET_DECISIONS.md` rows 5.3 to 7.8).

## Questions for the maintainer that belong here

1. The unit's scope, given his larger intentions (tuning, a measurement tool).
2. The open rows of 09 A15.
