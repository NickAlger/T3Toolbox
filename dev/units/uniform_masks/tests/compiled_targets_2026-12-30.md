# Compiled runs for the uniform layer: what is compiled, what runs it today, and a short list

## In short

- **Six tests** cover every program worth a compiled run: three fits (E) and three single programs (D). Two of them (1 and 6) extend tests that exist.
- **With masks as data, only the first run costs anything.** Newton-CG took 27 s the first time (19 s of it compiling), then 0.4 s, and 0.6 s at other ranks. So one test can check several rank patterns almost for free.
- **Cost:** about 140 s with nothing cached, on a busy machine. Today's 38 compiled tests are recorded at 1,151 s. The two figures are not measured alike; take it as several times less.

## The programs

"Any ranks" means: one program serves every set of ranks at one set of padded widths.

| | Program | Where | Reached from `ut3` by | What the design intends | Written in |
|---|---|---|---|---|---|
| P1 | The CG loop of Newton-CG (`while_loop`) | `backend/optimization/optimizers.py`, `_cg_core` | `newton_cg(use_jit=True)` | Any ranks; new tolerance or trust radius compiles nothing; at most two per fit (Gauss-Newton, exact) | docstring of `optimizers.newton_cg`; `fitting_and_optimization.md` 4.5 |
| P2 | The other parts of a Newton step (frame, gradient, Riesz map, retraction, objective), one program each | same file, `_one_program`; `geometry._member` | the same; off with `Plan(compiled=False)` | A second run compiles nothing | same; `parameters_not_closures.md` |
| P3 | One step of stochastic gradient descent; one step of Adam | same file, `_mc_sgd_step`, `_adam_step` | `mc_sgd`, `adam` with `use_jit=True` | Compiled once; the draw stays outside | `fitting_and_optimization.md` 4.5 |
| P4 | The whole alignment loop | `backend/algebra/uniform_augmented_frames.py`, `_ufv_aligned_loop_kernel` | `aligned_augmented_frame(use_jit=True)`, `fitting.augmented_start(use_jit=True)` | Any ranks, any tolerance; another `max_passes` is another program | `aligned_augmented_frame.md`, "Jit or eager" |
| P5 | One sampling call; its chunks are a `lax.scan` inside | `backend/sampling/sampling_variables.py`, `_program_in_sequence` | the sampling functions on jax arrays, `compiled=True` by default | Any ranks; `compiled=False` runs operation by operation | `sampling_variables.md`, "On jax a call is one compiled program" |
| P6 | The same call over several devices (`shard_map`), or all modes at once (`vmap`) | same file | `Plan(mesh=...)`, `Plan(sites_at_once=True)` | No sample moves between devices | same page |
| P7 | The objective and the reference gradient between levels of a rank continuation | `experimental/rank_continuation.py`, `_compiled` | `fit_with_rank_continuation` (`use_jit=True` by default) | Levels of one width reuse everything | its docstring |
| P8 | Queries compiled to ask XLA how much memory they need | `backend/optimization/fitting.py`, `_compiled_memory` | `plan_within`, `measured_plan` on jax arrays | A measurement, not a speed-up | `fitting_and_optimization.md` |

Sweeps along the chain (T3-SVD, orthogonalization, inner product) use `lax.scan` through a shared helper, with no flag. `gradient_descent` has no `use_jit`, by design.

## Today's compiled tests on the uniform layer

Seconds as recorded in `.testmondata`: coverage on, cache state unknown, numpy and ragged parts of a test included. "Old" means the bundled classes about to go.

| Programs | Tests | Assert | Objects | s |
|---|---|---|---|---|
| P1, P2 | `test_dispatch`: 5 Newton tests, uniform only | CG compiled at most once a run, none in a second; the clock adds none | old | 84 |
| P1, P2 | `test_dispatch`: `TestNewtonStepInPrograms` (3), `TestPlanUnderJit` `test_newton_cg`, `test_all_settings_together` | numpy's steps; a second run compiles nothing; one program per plan | old, both layers | 253 |
| P1-P3 | `backend/test_points_with_masks`: `TestTheSameFits` (3) | same losses as the older geometries | old beside new | 73 |
| P1, P2 | same file: `test_ranks_that_grow_compile_nothing_new` | ranks 1, 2, 3 at one width; finds the tensor | new | 7 |
| P1, P2, P4 | `test_ut3_fitting`: 4 tests | the tensor is found; the start agrees with the ragged one | new | 122 |
| P3 | `test_dispatch`: the 2 `test_the_stochastic_steps...` | numpy's steps; one program per plan | old | 15 |
| P4 | `test_dispatch`: 4 uniform, 4 on both layers | equal to eager; compile counts 1, 0, 1 | old | 340 |
| P4 | `backend/test_traced_augmented_start` (2) | masks as data give the same start; other ranks compile nothing | new | 57 |
| P4 | `test_ut3_augmented_frames::test_the_aligned_frame` | captures as much of the hint as the old class | new | 11 |
| P5 | `test_dispatch::test_the_sampling_methods_take_compiled`; `test_sampling_uniform::test_two_rank_patterns_are_one_program` | `compiled=` reaches the engine; one program for two rank patterns | old | 9 |
| P6 | `test_samples_on_devices::TestAFit::test_newton_cg` | numpy's steps on four devices | old, both layers | 108 |
| P8 | `test_dispatch::TestPlanWithinOnJax` (3) | the predicted memory is XLA's, to 1% | old | 58 |
| P1, P2, P4, P7 | `test_rank_continuation::test_levels_of_one_width_compile_nothing` | nothing compiled after the second level | new | 16 |
| **Total** | **38 tests** | | | **1,151** |

Three more tests (131 s) are the tables of traced masks, `test_ut3_traced_masks.py` and `backend/test_traced_masks.py`. They compile and run every function that takes masks, though their purpose is the tracing one.

## The proposed list: six tests

Size: shape (6, 6, 5), true ranks 2 or 3, padded widths 4, 60 to 300 samples, except 1, which used shape (8, 7, 6) and 400. "Cold" is measured in a fresh process with no cache, "again" is a further run in that process, at other ranks except in 1. "Compiles nothing" is counted with `jax.monitoring`, as the newer tests do.

| | Form | Compiled | What is run | Asserted | Cold, s | Again, s | Stands in for |
|---|---|---|---|---|---|---|---|
| 1 | E | P1 (Gauss-Newton), P2, P4, P7 | Rank continuation on applies, ranks 1 to 3. Extends `test_levels_of_one_width_compile_nothing` | Levels after the second compile nothing; the tensor is found (measured error 3e-4) | 44 | 15 in a new process with the disk cache | the growing-ranks test; the compiled augmented starts |
| 2 | E | P1 (exact), P2 | `newton_cg`, exact Hessian, `ut3.MANIFOLD`, probes; then a second problem at other ranks | Both stop on the gradient and find the tensor (errors 4e-7, 1e-6; 10 and 14 steps); the second compiles nothing | 27 | 0.6 | the plain Newton runs |
| 3 | E | P1, P2 with tied factors; the scan of P5 | The same on `ut3.shared(ut3.MANIFOLD, ...)`, applies in chunks under a plan | As 2, and the Tucker factors are tied (tying not checked in my run) | 27 to 33 | 0.4 | the shared and the chunked runs |
| 4 | D | P3 | `mc_sgd` on the manifold and `adam` corewise, 40 steps, two rank patterns | Runs; the second pattern compiles nothing; for `mc_sgd` the loss falls | 11 to 13 | 0.2 | the 2 stochastic tests |
| 5 | D | P5 | `probe` and `apply_corewise_transpose`, `compiled=True` and `False`, two rank patterns | One engine program with `True`, none with `False`; the second pattern compiles nothing | 4 | 0.03 | the 2 sampling tests |
| 6 | D | P4 | `ut3.aligned_augmented_frame` with the caller's own projection. Extends `test_the_aligned_frame` | A second call at other ranks and another tolerance compiles nothing | 20 | 0.2 | the alignment-loop tests |

Total cold: about 135 to 145 s. If the list should be shorter, 6 goes first: 1 runs the same loop, and 6 adds only the caller's projection as part of the key.

**What would then be more than is needed** (for the maintainer to decide; nothing removed):

| Tests | Recorded, s | Remark |
|---|---|---|
| `test_dispatch`: Newton, uniform only (5) | 84 | covered by 1 to 3, except `hessian='switch'` and the clock |
| `test_dispatch`: Newton, both layers (5) | 253 | the uniform half; the ragged half is a question of its own |
| `test_dispatch`: alignment and starts (8) | 340 | the same; the eager jax cases belong to dispatch |
| `test_dispatch`: stochastic (2) and `compiled=` (1) | 23 | 5 checks 2 of the 18 sampling functions; that all 18 pass the keyword on needs no compiling |
| `backend/test_points_with_masks`: `TestTheSameFits`, compiled half | part of 73 | the older geometries it compares with are to go |
| `backend/test_points_with_masks`: growing ranks | 7 | covered by 1 |
| `test_ut3_fitting::test_newton_cg_finds_the_tensor`, compiled cases | part of 83 | keep its numpy cases |
| `backend/test_traced_augmented_start` (2) | 57 | the second is covered by 1; the first compares with masks as constants |

## Left out, and why

| Not given a run of its own | Why |
|---|---|
| Newton-CG on the corewise geometries | Same loop, simpler geometry. If wanted: 4 steps cost 7 s |
| `hessian='switch'` | It uses the programs of 1 and 2; when to switch is a numpy question |
| Every kind of data with every geometry and Hessian | A net, not a list; tracing covers it |
| Several devices (P6) | About the engine, not this layer. One uniform case of the existing test, on the new objects, would do |
| Memory predictions (P8) | A claim about XLA's accounting, not a program meant for speed; belongs with the plans |
| `Plan(compiled=False)`, `sites_at_once` in a fit | Settings; 5 covers the flag, the engine's own tests the rest |
| T3-SVD, orthogonalization, inner product | No flag of their own; tracing covers them, and the fits run several |

## Surprises

1. **A new regularization strength compiles again.** Changing `IdentityRegularizer(1e-3)` to `1e-4` rebuilt four programs, the CG loop among them: about 4 s compiling in a 2-step fit. The code says the strength is deliberately part of the key. But `parameters_not_closures.md` says a value belongs there only if the program's structure depends on it, and this one's does not. A sweep over strengths pays each time.
2. **In CI the newest compile-count tests run only on the old leg** (Python 3.9, jax 0.4.30). The current-jax leg sets `T3TOOLBOX_TYPE_TEST_MODE`, under which those three are skipped. In the new tests, skip only the count and keep the run.
3. **Paths with no compiled test on the new objects:** `mc_sgd` and `adam` called through `ut3`, and `compiled=` on the `ut3` sampling functions. Both work in my runs.
4. **Two documentation pages are behind the code.** `uniform_masks_vs_ranks.md` says masks are always on the host; `uniform_backend_jit_recipe.md` says the optimizers do not yet take masks as data. They do.
5. **No unexpected recompiling in what I tried.** After one fit, others with a given start, a start of non-minimal ranks, `timing`, `verbose`, or inputs already on jax compiled at most 9 small programs (under 0.6 s).

I found no flag that does nothing.

## How sure

- **Ran:** all six proposals as scripts, one process at a time, in single precision, on jax's current version only. Not as tests, and not on jax 0.4.30.
- **Timings are rough and probably high:** the load was 9 to 12 on 4 cores.
- **Read:** the compile sites, most of the tests in the table, and the existing ledger. The two-layer tests' costs are not split by layer.
- **Not run:** any existing test, several devices, a GPU. I did not check each older test's every assertion against the six; the ledger is the place for that before anything goes.
- **Scripts:** `cand_common.py`, `cand_fits.py`, `cand_other.py`, `total.py` in the reader's scratch folder.
