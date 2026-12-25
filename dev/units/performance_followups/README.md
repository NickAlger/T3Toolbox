# U24. After the performance arc: follow-ups

**Purpose.** The performance arc (U5, U6, U10) was closed on 2026-12-25 and is archived in
`dev/archive/performance_2026-12-25/` (read its `ARCHIVED.md` first, then `PLAN.md`, section "State on 2026-12-25").
This unit holds what that work left open: small faults of the same kind as those it fixed, things to measure when a
GPU machine is next up, efficiencies of the engine that were listed and not built, and stale text met on the way.
Nothing here blocks anything.

**Kind of session.** A list: independent work through small items, except where an item says it is the maintainer's.
**Size:** small items; the engine efficiencies (C) are each medium. **Depends on:** nothing. **Waiting on it:**
nothing.

**How to write about performance here** (the maintainer, 2026-12-24): say what was measured and by how much; a
difference of a percent or two is noise, and a small real cost is not a reason for a special case. **How to test a
fit** (the same, 2026-12-25): assert what the fit claims, not how many steps it took; paths differ by rounding between
machines.

## Items

Kinds: F fix, D decision (the maintainer's), M measure, B build, Doc. "Record" is where the item is written up, under
`dev/archive/performance_2026-12-25/` unless it says otherwise.

### A. Small faults, the same kind as those fixed

| # | What | Record | Kind |
|---|---|---|---|
| A1 | Norms still taken by squaring, so wrong above about 1.8e19 in float32 (1.3e154 in float64) and below about 1e-20: `COREWISE.norm` of a corewise tangent (`corewise_vectors.py`, both layers); `corewise_norm` and through it `corewise_err`, `corewise_relerr` (`backend/base/corewise.py`); `_cores_allclose` and `_supercores_allclose` behind `allclose` of frames and base points; the experimental `ufv_weighted_norm`. Each is a line or two with `linalg._largest_magnitude`, as in `29ef556f4`, `99b8618ed`, `5c8a59628` | `PLAN.md`, "Left for later" | F |
| A2 | Read only, not run, same pattern: the norms in `sharing.py`, the movements in the augmented frames, `geometry.t3_left_orthogonal_norm_sq`, `filtered_reciprocal` with a damping. Tangents with shared factors were not tested at extreme sizes | the implementers' reports quoted in `PLAN.md` | M then F |
| A3 | `norm(use_orthogonalization=False)` is the root of `<x, x>`, right only where the square of the norm is representable (stated in the docstrings). A zipper that rescales its carry at each mode would lift that: about 30 lines and a new step function | commit `29ef556f4` | D |
| A4 | `is_gauged()` at extreme norms raises numpy's "overflow encountered in cast" (the values are right); not traced | CI log of `a101b5064` | F |
| A5 | A raw-data user of the uniform layer has only `utv_corewise_inner(u, u, ...) ** 0.5` for a tangent's norm, which `docs/howdoi/stacking.md` and `tangent_vectors.md` recommend and which has the old limit; `_utv_corewise_norm` is private because a public name is the maintainer's call | commit `5c8a59628` | D |
| A6 | Under `jit`, a traced rank cap gives "iteration over a 0-d array"; `rtol` a raw `ConcretizationTypeError`; the uniform `t3svd` has no `rtol` (LF #50). Was U10 item 8, untouched | `unit_pages/U10_performance_options_README.md`, item 8 | message + F |
| A7 | `jet_contract` gives wrong coefficients when `order` exceeds a truncated operand's jet (documented) (LF #24); only the letters P, W, K, C, and `lens=`, `over_orders=` required (LF #25, #26); `contract('XaY,XaY->')` refused as underdetermined though every split gives the same value (LF S4). Were U5 items 4 to 6, untouched | `unit_pages/U5_contractions_README.md` | F / D |
| A8 | The three data-metric functions (`probe_data_metric`, `apply_data_metric`, `entries_data_metric`) cannot refuse a weight per sample: they are not told where the samples end, so on unstacked data it is read as one per base point. The engine and the batches refuse it | commit `a0bbec9ff` | D |
| A9 | `measured_plan(pairs=True)` finds the steps a product uses by replacing `contractions.jet_contract` for one tiny product: contained and restored, not thread-safe. A declared table from each rule to its step strings would replace it | `REPORT_2026-12-25.html`, F | B |

### B. To measure when a GPU machine is next up

| # | What | Record | Kind |
|---|---|---|---|
| B1 | `measured_plan` after its last change: the quarter-size chunk candidate was added after the GPU run and has only run on a CPU | `gpu_closing_2026-12-25/RESULTS.md`, M1 | M |
| B2 | Peak memory of the two fits split over devices rose on one GPU between the two sessions (45.2 to 53.3 GB, 51.0 to 66.9 GB). That fits the fault fixed afterwards (a finished model's arrays not freed, `48cc846c7`), but those fits were not rerun with the fix | `gpu_closing_2026-12-25/RESULTS.md`, M6 | M |
| B3 | Not measured on a GPU at all: entries batches, stacks of base points, float32, budgets above 60 GB, exact products in the memory comparison of compiled against not; one GPU type; synthetic problems with a decaying spectrum | both `RESULTS.md` | M |
| B4 | `sharing=` at scale, and a block of weight exactly 0 at `J = degree` (was U6 item 5; its other parts were answered: memory, chunking, and how much of a uniform fit's time is compiling) | `unit_pages/U6_benchmark_README.md` | M |
| B5 | T3Polynomial's migration to this branch, the consumer's side of the benchmark (was U6 item 3). Not work in this repository | the same | — |

### C. Choices and efficiencies listed and not built

| # | What | Record | Kind |
|---|---|---|---|
| C1 | **A different default pair for the two sweep steps of an apply product on jax.** The pairs search of `measured_plan` gained 1.47 times there on a GPU (medium apply, Gauss-Newton: `(1, 2)` at the two `mu` steps), and 24% on the exact apply product the day before. The default rule (smallest intermediate) picks otherwise. Changing the default for those steps would give most of that without a search | `gpu_closing_2026-12-25/RESULTS.md`, M1; `gpu_validation_2026-12-24/RESULTS.md`, V3 | D then B |
| C2 | `plan_within` reads its memory lines at chunks of 256 and 1024, where XLA's dot merger doubles the scratch of jets, so it can return half the chunk that fits; and its limit of 4 GB of scratch (`enough`) cost 1.6 times on an exact product with jets. `measured_plan` finds the larger chunk; whether `plan_within`'s rule should change is open | `PLAN.md`, "Found while building"; `gpu_validation_2026-12-24/RESULTS.md`, V1 | D |
| C3 | `plan_within` on an entries batch whose count is not divisible by its smallest chunk tries only the whole batch, and does not suggest a count | commit `a0bbec9ff` | D |
| C4 | Splitting a batch over devices is by hand for each array, the number of chunks must be a multiple of the number of devices, and `plan_within` plans for one device: a helper that places a batch was asked for by nobody yet | `gpu_validation_2026-12-24/RESULTS.md`, V2 | D |
| C5 | The memo of compiled engine programs is bounded at 512 by judgement; `_program_on_devices` is unbounded | commit `0eba4be03` | D |
| C6 | Engine efficiencies (was U10 item 12): Gauss-Newton product fusion for probes; cheaper rules (`nu` through `L`; `nu_tilde` as residual times `nu`); choosing a route by what is held; the entries scatter `np.add.at`; zero slots of affine jets; a scan over several jet axes. (Its part "exact mode recomputing `nu_L` at each `Kp`" is answered by `Plan.hold` and `recomputed_names`.) | `unit_pages/U10_performance_options_README.md`, item 12 | M then B |
| C7 | Defaults decided in principle and not built (was U10 item 4, the engine's part): order 0 as the one-coefficient case of jets, on the maintainer's condition "only if order 0 loses no performance" (never measured at scale; was also U6 item 4); skipping the engine's input masking (nothing is promised about padding since 2026-12-06); `optimize='greedy'` in the dense reference. The optimizers' part went to U12 | `unit_pages/U10_performance_options_README.md`, item 4 | D |
| C8 | `corewise_stack_norm` speed (was U10 item 9). It now flattens its leaves into one vector per stack element to take one scale; not timed | `unit_pages/U10_performance_options_README.md`, item 9; commit `5c8a59628` | M |
| C9 | The suite's slow tests added by this arc: `tests/test_measured_plan.py` (about 110 s), `test_a_call_on_jax_has_numpys_values` (37 s; 87 s on jax 0.4.30); and the `jet_contract` jit test of `tests/test_dispatch.py` (about a minute; was part of U10 item 7) | the commits' messages | D |

### D. Stale text met on the way

| # | What | Kind |
|---|---|---|
| D1 | `docs/fitting_and_optimization.md`, section 4.13: the phase table lists the old phases `sweep` and `residual`, and its cold-run compile table predates the compiled programs | Doc |
| D2 | `t3toolbox/optimizers.py` calls uniform "the speed path" (measured: ragged ran 1.1 to 3.2 times faster on GPUs at these sizes) | Doc |
| D3 | `docs/user_guide.rst` describes `optimizers.least_squares_problem`, which does not exist | Doc |
| D4 | The glossary says the identity regularizer is scaled by `batch/n` in minibatch steps; the code does not | Doc or F |
| D5 | `adam`'s manifold warning points one frame too high; the `_parse_arguments` docstring says `fit_variables` calls it | Doc |
| D6 | `_jitted` exists twice, in `augmented_frames.py` and in the backend `optimizers.py` | R |

## Went elsewhere

| What | Where |
|---|---|
| Traced masks (no recompile when uniform ranks change), mask values in a type pattern, and the padded rank ladder | the maintainer is planning it (`dev/unbundled_masks_recon/`, his folder). The older notes: `dev/archive/performance_2026-12-25/IDEA_traced_masks_for_part2.md`, `jit_recompile_scout.md` |
| Open legs as sample axes or as a leg letter | U11, item 0 (`dev/units/packed_layout/`) |
| Trial-point policies, several MC-SGD steps in one program, minibatch draws from a batch split over devices | U12, items 16 to 18 (`dev/units/optimizers/`) |
| The layout of `contractions.py`, and an internals section for `jet_contract` | U17, items 16 and 17 (`dev/units/readability/`) |
| The contractions how-do-I page, and the page on memory and cost | U21 (`dev/units/howdoi/`) |
| Weights that depend on the sample, removed 2026-12-24 | `dev/parked/README.md` |
| The two intermittent tests, and the tests that the gate's `affected` step cannot see | `dev/HANDOFF.md`, "Standing facts" |

## Read first

`dev/archive/performance_2026-12-25/ARCHIVED.md`; `docs/howdoi/plans.md` and `docs/fitting_and_optimization.md`
sections 2.5 to 2.8 for what a user has; `docs/sampling_variables.md`, "On jax a call is one compiled program".

## Questions for the maintainer that belong here

1. C1: should the default pair for the sweep steps of an apply product differ on jax? It is the one measured gain
   left on the table (1.47 times on one kind of GPU), and it would make the default rule depend on the backend.
2. A3 and A5: are the limits of the unorthogonalized norm and of the raw uniform inner product worth lifting, or
   are the docstrings enough?
