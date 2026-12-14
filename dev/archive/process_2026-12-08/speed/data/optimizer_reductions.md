# Optimizer test reductions, measured

Each time is pytest's `call` time for the test alone in a fresh process, no jax disk cache, idle laptop (the survey's
seconds were from a busy suite run and are about 1.5-2x these). Patch: `optimizer_reductions.patch` (applies to the
real `tests/`; the two `test_dispatch.py` helper changes are left out). "Break" = a deliberate change in the scratch
copy's library, reverted after; every break listed was caught by the original test too unless said otherwise.

| Test | s before | s after | What changed | What it still claims | What is lost | How checked it can fail |
|---|---|---|---|---|---|---|
| `test_optimizers_frontend` `TestFrontendExactNewton::test_frontend_is_the_backend_run_bitwise` | 28.4 | 3.9 | level-1 fit capped at 12 rows (new `level1_max_newton` argument of `_restart_problem`, default 80); runs 12 -> 3 rows, uniform 6 -> 3 | frontend run = backend run on its twin, bitwise, for the 5 option sets + uniform GN | rows 3-11 (forcing term below its 0.5 cap from row 3-6, later rejections/shrinks, the gradient stop) | break A: `curvature_damping` not forwarded -> fails; break B: `cg_forcing_power * 0.999` forwarded -> fails (2 subtests) |
| same, `test_options_with_no_effect_and_unbuilt_geometries_raise` | 6.5 | 1.2 | level-1 fit capped at 12; exact runs 3 -> 1 row | same (the raises; row 0 is 'exact' on four shared geometries) | nothing it asserted | not separately broken (assertions read only row 0 and the raises) |
| `TestFrontendExactNewtonPlainKinds::test_probe` | 3.8 | 2.1 | GN capped at exact's steps + 1 (the inequality `ex < gn` is decided by then; assertion unchanged); twin = frontend 3 rows vs backend 3 rows (was backend to convergence); uniform 8 -> 3 | exact converges, fewer steps than GN; frontend = backend over 3 rows | twin over rows 3+: see note 1 | break B: missed at 3 rows, caught at 7-8 rows; caught by the mocked `test_newton_cg_forwards_each_keyword` |
| `...PlainKinds::test_apply` | 6.1 | 3.0 | as test_probe | as test_probe | as test_probe | as test_probe |
| `...PlainKinds::test_entries` | 3.0 | 1.3 | as test_probe | as test_probe | as test_probe | as test_probe |
| `TestFrontendExactNewtonDerivativeKinds::test_apply_derivatives` | 6.5 | 4.3 | twin 3 rows; uniform 8 -> 3 (GN still runs to convergence: same-minimum claim) | as before, twin over 3 rows | as test_probe | as test_probe |
| `...DerivativeKinds::test_entries_derivatives` | 7.5 | 5.2 | as above | as above | as above | as above |
| `backend/test_optimizers` `TestSwitchNewton::test_forced_at_zero_is_exact` | 31.9 | 14.4 | 8 rows on 'ragged manifold', 3 rows on the other six cases (`rows()` helper) | switch_k=0 IS the exact run, bitwise, every case and both step controls | long runs on 6 cases; rows 0-2 hold a rejection (corewise, shared) and a backtrack (all); lost: uniform manifold's row-4 rejection | late-only break (`switch_power` used only for rows <= 4): caught (by the long case) |
| same, `test_threshold_disabled_is_gauss_newton` | 17.4 | 6.9 | as above | switch_tau=0 IS the GN run, bitwise | as above | late-only break (GN-phase pHp computed the exact way from row 5): caught |
| `test_optimizers_frontend` `TestFrontendOptimizers::test_mc_sgd_and_adam_adapters` | 5.9 | 2.2 | mc_sgd 400 -> 100 steps, adam 500 -> 300 | unchanged: type, and true error < 0.4 x e0 | margin: mc_sgd < 0.001 e0 at 100 (seeds 5,6,7); adam 0.10-0.24 e0 at 250-300 (was ~0.05) | break E: mc_sgd frontend returns its start -> fails |
| `TestFrontendUniformOptimizers::test_mc_sgd_and_adam_adapters` | 8.6 | 2.9 | as above | unchanged | margin as above | break E -> fails |
| `TestFrontendOptimizers::test_stochastic_regularizer` | 9.1 | 1.8 | mc_sgd 400 -> 50, adam 500 -> 100 | unchanged: regularized norm < unregularized | none; adam's shrink is larger at 100 (9e-4 rel.) than at 500 (1.6e-5) | break D: adam frontend drops the regularizer -> fails |
| `test_oracle_sweep` `TestO2OptimizerOracleSweep::test_pairwise_subset` | 115.5 | 34.2 | rule (77 configs) -> explicit 27-config greedy covering design `_PAIRWISE`; the test also asserts it covers every 2-way pair of the 176 configs (keys gathered through the filter, no copy of the enumeration) | every 2-way pair, now complete (old rule missed 6 of 111) | 3-way crossings the old rule ran (e.g. kind x weight x reg on the unshared manifold); the full matrix stays in the slow tier | break F: corewise retraction step x1.01 at d=2 -> new design fails, OLD rule passes |
| `test_dispatch` `TestAlignedPaddedFrameFrontend::test_newton_cg_keywords` | 60.0 | 53.7 | max_newton 2 -> 1 (only row 0 is compared) | unchanged | nothing asserted | break H: padded_from dropped under use_jit -> fails |
| **total** | **310.2** | **137.1** | | | | |

Note 1 (the twins at 3 rows). The frontend adds set-up (geometry, x0 reduction, batch) and forwarded keywords. A
set-up difference shows at row 0. A keyword whose effect starts late does not: the forcing term is capped at 0.5 until
rows 3-7 here, so a 0.1 % error in the forwarded `cg_forcing_power` (break B) passes the 3-row kinds twins. It is
caught by the reduced bitwise test (its `cg_forcing_power=1.0` subtest) and instantly by the mocked
`test_newton_cg_forwards_each_keyword`. If each twin should catch it on its own: 8-row twins catch it in every kinds
test; times then bitwise 10.7, probe 3.2, apply 3.6, entries 2.0, apply_der 5.5, entries_der 6.1 (total after: 148 s
instead of 137 s).

## Tried and not counted

| Test | s before | s after | Why not |
|---|---|---|---|
| `TestAlignedPaddedFrameFrontend::test_twins` at `max_passes=1` | 90.9 | 79.7 | saves 11 s only, and loses the truncating pass under jax through the frontend; reverted |
| `test_newton_cg_keywords` without the uniform use_jit run | 60.0 | 25.9 | a change of claim (uniform frontend with padded_from + cone under jit); not applied |
| `test_zero_padded_shared_restart_through_the_(uniform_)frontend`, twin over 3 rows | 6.3 / 9.4 | 5.0 / 7.4 | needs an extra frontend run; at 8 rows it is slower than before (8.1 / 9.2); reverted |
| `test_zero_padded_restart_through_the_frontend`, GN capped at 2 x exact + 1 | 10.1 | - | drops the assertion that GN converges; not applied |

## Event rows (first row of each event kind, full frontend runs)

| Run | rows | boundary | expand | shrink | reject | backtrack | forcing < 0.5 |
|---|---|---|---|---|---|---|---|
| bitwise exact | 11 | 0 | 1 | 2 | - | - | 4 |
| bitwise exact, damping 0, power 1, radius 0.3 | 12 | 0 | 1 | - | - | - | 0 |
| bitwise exact line search, warm start | 12 | - | - | - | - | 3 | 6 |
| bitwise GN trust region | 12 | 0 | 1 | - | - | - | 3 |
| bitwise GN | 12 | - | - | - | - | - | 3 |
| plain probe / apply / entries | 14 / 25 / 17 | 0 / 0 / 0 | 2 / 4 / 7 | 5 / 1 / 8 | 4 / 0 / 7 | - | 6 / 7 / 4 |
| apply_der / entries_der | 19 / 25 | 0 / 0 | 2 / 3 | 3 / 8 | 5 / 13 | - | 5 / 5 |
