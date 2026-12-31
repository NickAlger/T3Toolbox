# Fits, the optimizers on the uniform layer: a check of the tests

Checked: `tests/uniform/test_fits.py` (frontend, 24 tests, one an expected failure) and `tests/uniform/test_backend_fits.py` (backend, 19 tests).

- 43 faults were planted before the tests were opened. **Six are seen by neither file.** The frontend file misses 14, the backend file 13.
- The one that matters: **a wrong term in the exact Hessian passes both files**, because every one-step test starts almost at a critical point. One changed number per file repairs it (F1), and with
  it a retraction of first order is seen by the one-step tests as well, which it is not now.
- No wrong number was found in the library. The dense model that the tests stand on agrees with finite differences on all four geometries.
- At the tests' own seeds everything passes. At eight other sets of seeds one test failed once (`test_options`, P1): a claim about the path.
- Time: 27.5 s and 15.1 s on a nearly idle machine, 60 s and 33 s at a load of 11.

## 1. The faults

Each is an edit of a copy of `t3toolbox/`. With inputs of my own I saw that each changes a result or a refusal. Every run printed which copy it imported. Only the tests a fault can reach were run. `b/` is `backend/optimization/`,
`f/` the frontend. The names of tests are shortened: without a class they are of `TestNewtonCG`, `rate` is `test_the_rate_near_a_minimizer`, `one_step` is
`test_one_step_is_the_dense_newton_step`, `non_minimal`, `low_rank`, `zero_start` and `keeps_or_descends` likewise.

| Fault | What is wrong | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `curv_left_out` | exact Hessian: the CG product leaves the curvature term out | b/fitting | one_step, rate | one_step, rate_shared |
| `curv_half` | exact Hessian: the curvature term times 1/2 | b/fitting | one_step, options, switch, rate | one_step, switch_options, rate_shared |
| `curv_no_weingarten_grad` | exact Hessian: K_{grad f} not subtracted (vanishes at a minimizer) | b/fitting | **no** | **no** |
| `curv_none_at_two_modes` | exact Hessian: no curvature term at d = 2 as at d = 1 | b/geometry | **no** | **no** |
| `hvp_five_percent` | the Gauss-Newton product 5 % too large (Gauss-Newton mode) | b/fitting | no_masks, one_step, options, singular_gauss_newton | linear_system, one_step |
| `shared_gradient_untied` | shared manifold, exact: K_{grad f} is made of the gradient of the unshared problem | b/fitting | one_step | one_step, switch_options, rate_shared |
| `cg_never_tightens` | the forcing term is always 0.5 | b/optimizers | one_step, options, singular_gauss_newton, rate | curvature_damping, linear_system, one_step, switch_options, rate_shared |
| `cg_five_iterations` | CG stops after 5 iterations whatever the residual | b/optimizers | low_rank, one_step, options, singular_gauss_newton, non_minimal, rate | curvature_damping, linear_system, one_step, rate_shared |
| `cg_steepest` | CG without its conjugate directions (beta = 0): steepest descent | b/optimizers | singular_gauss_newton | curvature_damping, linear_system, one_step, rate_shared |
| `tr_accepts_all` | trust region: every trial is accepted | b/optimizers | **no** | keeps_or_descends |
| `tr_never_grows` | trust region: the radius is never enlarged | b/optimizers | **no** | **no** |
| `tr_never_shrinks` | trust region: the radius shrinks only on a non-finite ratio | b/optimizers | regularizer, zero_start | **no** |
| `tr_radius_unread` | trust region: CG is not told the radius | b/optimizers | a_radius_that_binds, regularizer, zero_start | **no** |
| `tr_rejected_value_kept` | trust region: after a rejection the objective of the rejected trial is carried | b/optimizers | **no** | keeps_or_descends |
| `ls_accepts_all` | Newton line search: the full step always | b/optimizers | options | line_search |
| `stop_reference_at_start` | the 'zero' reference is the gradient at the start | b/optimizers | rate | reference_of_the_stop, rate_shared |
| `stop_on_small_change` | stops with 'gradient' once the relative change of f fell below 1e-6 | b/optimizers | history, options, regularizer, rate | line_search, rate_shared |
| `stop_reads_cg_reference` | the Newton stop uses the CG reference (seen when g0norm_cg is given) | b/optimizers | one_step, options, singular_gauss_newton | curvature_damping, one_step |
| `explicit_zero_not_refused` | g0_reference='zero' on a corewise geometry falls back to the start without an error | b/optimizers | **no** | reference_of_the_stop |
| `accepted_counts_rejected` | stats['newton_accepted'] counts the rejected trials too | b/optimizers | **no** | **no** |
| `switch_never` | hessian='switch' never switches | b/optimizers | options, switch | switch_options |
| `retraction_first_order` | manifold retraction: R(v (1 + \|v\|/\|x\|)), of first order only | b/geometry | a_radius_that_binds, zero_start | **no** |
| `inner_left_for_right` | manifold inner: the right bond of H is read through the left basis' mask | b/geometry | a_radius_that_binds, history, one_step, options, regularizer, switch | GradientDescent.one_step, GradientDescent.stop, MCSGD.one_step, PointNormSq.point_norm_sq, curvature_damping, one_step, reference_of_the_stop, start_base_point, switch_options, rate_shared |
| `shared_result_untied` | shared manifold: the retraction does not tie the factors | b/geometry | GradientDescent.misfit_falls, low_rank, zero_start | GradientDescent.stop, switch_options, rate_shared |
| `shared_corewise_first_mode` | shared corewise: each group gets the gradient of its first mode, not the mean | b/geometry | Adam.misfit_falls, one_step, singular_gauss_newton | Adam.steps, GradientDescent.one_step, MCSGD.one_step, one_step |
| `shared_corewise_two_of_three` | shared corewise: only the first two modes of a group are tied | b/geometry | **no** | **no** |
| `start_not_tied` | frontend: a start with untied factors is not tied on a shared corewise geometry | f/fitting | Adam.misfit_falls, low_rank | **no** |
| `right_leg_unchecked` | backend: only the left boundary leg is checked to have size 1 | b/geometry | WhatIsRefused.refused | **no** |
| `reg_not_in_gradient` | the regularizer is left out of the gradient | b/fitting | Adam.one_step, GradientDescent.options, MCSGD.one_step, history, one_step, regularizer | Adam.steps, GradientDescent.one_step, MCSGD.flat_draw, MCSGD.one_step, one_step |
| `reg_not_in_hvp` | the regularizer is left out of the Hessian product (CG), not of the quadratic form | b/fitting | history, one_step, regularizer | one_step |
| `reg_reads_padding` | corewise \|x\|^2 sums the padding too: rho at a start with junk | b/geometry | history | PointNormSq.point_norm_sq |
| `gd_accepts_all` | gradient descent: no line search | b/optimizers | **no** | GradientDescent.line_search |
| `gd_stops_on_square` | gradient descent: the stop compares \|g\|^2 and not \|g\| | b/optimizers | GradientDescent.options | GradientDescent.stop |
| `gd_reg_step` | gradient descent: the objective of a trial point leaves the regularizer out | b/optimizers | **no** | **no** |
| `sgd_same_batch` | mc_sgd: the first drawn batch is used at every step | b/optimizers | MCSGD.misfit_falls | **no** |
| `sgd_half_step` | mc_sgd: half the Cauchy length | b/optimizers | MCSGD.one_step | MCSGD.flat_draw, MCSGD.one_step |
| `sgd_gamma_dropped` | mc_sgd: the draw's scale is dropped (seen with a regularizer) | b/optimizers | MCSGD.one_step | MCSGD.flat_draw, MCSGD.one_step |
| `sgd_stops_when_falling` | mc_sgd: stops when the smoothed loss falls over the lag | b/optimizers | **no** | MCSGD.losses_and_stop |
| `adam_moments_kept` | adam: the updated moments are not carried to the next step | b/optimizers | **no** | Adam.steps |
| `adam_no_bias_correction` | adam: no bias correction | b/optimizers | Adam.one_step | Adam.steps |
| `adam_betas_swapped` | adam: the two betas exchanged | b/optimizers | **no** | Adam.steps |
| `adam_gamma_dropped` | frontend adam and mc_sgd: the scale of a user's draw is dropped (seen with a regularizer) | f/optimizers | Adam.one_step, MCSGD.one_step | **no** |
| `adam_no_cosine` | adam: cosine ignored: the rate does not decay | b/optimizers | **no** | Adam.steps |

Notes.

- Two faults of my first list changed no result and were exchanged before I read the tests: the lift factors of the unshared geometry on a shared one (another lift of the same vector: the Hessian was the same up to the damping), and the down
  mask in place of the up mask in the metric (the library leaves zeros there).
- `cg_steepest` was run in the frontend file on four of its tests only: the runs from far take many minutes with it.
- `tr_never_grows` is a poor trust region and not a wrong one: only the documented rule for the radius is broken.
- A miss in one file is no reproach where the fault is of the other: `right_leg_unchecked` and `start_not_tied` are tested in the frontend, `explicit_zero_not_refused` in the backend for `newton_cg`.
- Three things are seen only by accident, by a test with another subject. `retraction_first_order`: `test_a_radius_that_binds` and the start at zero. `tr_never_shrinks`: two runs from far that use up 100 iterations, and take
  three minutes over it. `sgd_same_batch`: a misfit that does not fall by the factor asked.

### The six that no test saw

**F1. `curv_no_weingarten_grad`: the term `K_{grad f}` of the exact Hessian left out.** The Riemannian Hessian is `J^T M J + L^T (K_{A^T M r} - K_{grad f}) L`. Without the last term the model is wrong wherever the gradient
is not zero. At a random point, `|p| = 1`, `<H p, p>` against the second difference of `f` along the retraction:

| | model | second difference | Gauss-Newton |
|---|---|---|---|
| library | 101.254 | 101.254 | 87.35 |
| fault | 174.254 | 101.254 | 87.35 |

It vanishes at a minimizer, so neither the rate nor any run that converges can show it, and rightly so. The one-step test is the test for it, and cannot see it: `near_critical` makes the gradient `1e-4` of its natural size.
That size was chosen for the retraction, whose `O(|p|^3)` has to stay below `rtol = 1e-3`; but there is far more room than is needed. The largest relative error of the step against the dense one, over Gauss-Newton and exact at six
seeds, for the two manifold cases of the frontend test (without their regularizer):

| `gradient=` | library | without `K_{grad f}`, exact (smallest over the seeds) | retraction of first order (smallest) |
|---|---|---|---|
| 1e-4 (now) | 9e-8 | 1e-4 | 8e-5 |
| **3e-3** | **8e-5** | **4e-3** | **2e-3** |
| 1e-2 | 9e-4 | 1e-2 | 7e-3 |

*Remedy:* `gradient=3e-3` in the call of `near_critical` in the two one-step tests, `rtol=1e-3` as it is. No new test, no new time. I tried it on copies of the two files: green on the library at six
sets of seeds; at the two I tried of each fault, the first is seen in all four manifold cases with the exact Hessian, and the first-order retraction in all eight manifold cases. (The family of the local model may hold the term too; it is not in this tree. The one-step test claims the
exact Hessian, so it is its place in any case.)

**F2. `curv_none_at_two_modes`: no curvature term at `d = 2`.** Shape `(5, 6)`, ranks 2: model 106.039, second difference 184.819, Gauss-Newton 106.039; the library gives 184.819. Every test has three modes, and the dense model is
written for three (`LETTERS`, `cores[:3]`, `range(6)`). `d = 1`, where the exact Hessian is Gauss-Newton's by a branch of its own, is not run either. *Remedy:* one step at `d = 1` and `d = 2`; the smallest way is the
second difference of `f` along `newton_cg`'s own retraction, which needs no dense model.

**F3. `shared_corewise_two_of_three`: in a group of three modes the third is not tied.** `ut3.shared(ut3.COREWISE, 'aaa')`, shape `(5, 5, 5)`, a tied start, five Newton steps: `|B0 - B1| = 0`, `|B0 - B2| = 1.56`; right is 0 and 0.
The only partition tested is `('a', 'b', 'a')`. *Remedy:* one shared case with three alike.

**F4. `gd_reg_step`: gradient descent compares trial points without the regularizer.** Corewise, a strong regularizer, 4 steps:

| | `stats['losses']` | the objective at the iterates |
|---|---|---|
| library | 5.638e8, 1.158e8, 3.755e7, 2.097e7 | the same |
| fault | 5.638e8, 9.691e7, 1.917e7, 3.145e6 | 5.638e8, 1.158e8, 3.755e7, 2.097e7 |

The tests read `losses` in the first row only, before any trial. *Remedy:* in `TestGradientDescent.test_one_step`, `n_iter=2` as well, and `losses[1]` against the objective at the point after one step.

**F5. `accepted_counts_rejected`: `stats['newton_accepted']` counts refused trials.** A run with 23 steps of which 18 were taken: 23 is returned, 18 is right. Neither `newton_accepted` nor `newton_steps` is read by a test.
*Remedy:* a line in `test_trust_region_keeps_or_descends`, which has both kinds of row.

**F6. `tr_never_grows`: the radius is never doubled.** After an accepted step on the boundary with ratio above 0.75 the next radius is the same; the docstring says twice. *Remedy:* if the rule is meant as a promise, a check of the
rows `tr_radius` in the same test; if not, leave it.

## 2. The claims agreed with the maintainer

| Claim | Made? | Would a faulty method that still converges be seen? |
|---|---|---|
| A. One step is the dense Newton step | Yes: eight cases in each file, all four geometries, both Hessians, with the binding radius in a test of its own | Yes for the Gauss-Newton part, the CG, the regularizer and `K_{A^T M r}`. **No** for `K_{grad f}` and the order of the retraction (F1) |
| B. The local rate | Yes: manifold (order 1.5) and shared manifold (order 2). The first run is part of the test and stops on the gradient; the dense Hessian at its result is positive definite with a condition number below 1e3, asserted; gradients are dense; Gauss-Newton is the control | Yes: `curv_left_out`, `curv_half`, `cg_never_tightens`, `cg_five_iterations`, `cg_steepest`, `shared_gradient_untied`, `stop_on_small_change` all still converge and all fail here. A first-order retraction does not, and should not: Newton keeps its rate with one |
| C. A few runs from far | Yes, all four geometries, shared ones from factors that differ; `gradient_descent`, `mc_sgd`, `adam` by a stated factor | It is not for that; `shared_result_untied` and `start_not_tied` are caught here |
| D. Stationarity from dense tensors | Yes, in the four runs from far, the regularized run and the switch. Not in `test_starts_where_a_singular_value_is_zero`, `test_start_of_ranks_that_are_not_minimal` and `test_start_base_point`, which compare the tensor found | `stop_on_small_change` is seen by `test_regularizer` |

## 3. The reading

The claims are mine, from the tests and the functions. Marks: **S** several claims in one test, **P** says something about the path or the instance that a correct run could break, **W** an input that cannot show a mistake it is there for,
**B** a bound or identity proved in the test, **H** a helper that had to be studied, **D** claimed twice, **R** the representation as it is stored today, **N** no claim stated.

`f` is the objective, `g` its gradient, `H` a Hessian, `s` a step.

### Frontend

| Test | Claim | Marks |
|---|---|---|
| `TestNewtonCG.one_step_is_the_dense_newton_step` | the tangent part of `X1 - X0` (corewise: `c1 - c0`) is `-H^{-1} g`, for `H` Gauss-Newton and exact | W1, B1, H1, D1 |
| `singular_gauss_newton` | corewise, `H` singular: `c1 - c0 = -H^+ g` | |
| `a_radius_that_binds` | `\|H^{-1} g\| > r` implies `\|s\| = r` and `<g, s> < 0` | |
| `the_rate_near_a_minimizer` | exact: `g_{k+1} <= g_k^1.4`; Gauss-Newton: `(g_5/g_2)^{1/3}` is within 0.5 to 1.2 of the spectral radius of `GN^{-1}(H - GN)` | B2, B3, H1 |
| `finds_a_low_rank_tensor` | data `A X*`: the result is `X*`, `\|g\| <= 1e-9 \|g(x0)\|`, ranks, legs, tied factors kept | |
| `starts_where_a_singular_value_is_zero` | the same from `X = 0`, and from a tensor of rank 1 padded with zeros | |
| `start_of_ranks_that_are_not_minimal` | the result is `X*`; ranks reduced on the manifold, kept on the corewise geometry | R1 |
| `regularizer` | `g = 0` at the result for `f + s/2 \|X\|^2`, and `\|X\| < \|X*\|` | |
| `history` | each row's `f`, misfit, `rho`, `delta_f`, `\|g\|`, `\|s\|/\|x\|` are those of the dense point | |
| `switch` | the rows are Gauss-Newton up to some `k`, exact after it, and the run ends at `\|g\| <= 1e-8 \|A^T y\|` | P2, D3 |
| `start_base_point` | the first `\|g\|` is `\|P_T w\|`, `T` the space of the frame given; `X*` is found; two refusals | S, H2, D4 |
| `options` | twelve options change what they should | S, P1, D2, D3 |
| `no_masks` | with `masks=None` the step is the Cauchy step over all slots | |
| `what_is_printed` | the relative errors by mode are the dense ones; `verbose` prints, `error_table=False` prints less; `timing` has a row for each step | S |
| `curvature_damping_is_refused` | a negative damping, one with Gauss-Newton, one on the corewise geometry: `ValueError` | N |
| `TestGradientDescent.misfit_falls` | `f(x_10) < f(x_0)/3`; the first loss is that of the tied start | B5 |
| `TestGradientDescent.options` | the Cauchy step with a regularizer; `g0norm`; no zero reference in the cores | S |
| `TestMCSGD.one_step` | the Cauchy step of `gamma` misfit(draw) `+ rho` | |
| `TestMCSGD.misfit_falls` | `f(x_25) < f(x_0)/3` | B5 |
| `TestAdam.one_step` | `s = -lr g/(\|g\| + eps)` | |
| `TestAdam.misfit_falls` | `f(x_60) < f(x_0)/3` | B5 |
| `TestAdam.warns_on_a_manifold_geometry` | a `RuntimeWarning` is given (expected failure: none is) | |
| `TestWhatIsRefused.refused` | six wrong inputs are refused by each of the four | |
| `TestWhatIsRefused.draws` | a draw without its scale, of another kind, of another order is refused | |

### Backend

| Test | Claim | Marks |
|---|---|---|
| `TestPointNormSq` | `\|X\|^2`, or the sum of the squares of the real core entries | |
| `TestUniformMinimal` | the same tensor at the ranks its unfoldings have, a group reduced together | |
| `TestNewtonCG.one_step_is_the_dense_newton_step` | as in the frontend, with the other step control, jets, chunks | W1, H1, D1 |
| `the_rate_near_a_minimizer_with_shared_factors` | exact with power 1: `g_{k+1} <= g_k^1.6`; Gauss-Newton as in the frontend | B2, B3, H1 |
| `linear_system` | `\|H s + g\| <= eta \|g\|`, `eta = min(1/2, (\|g\|/g0)^p)`; one CG iteration is the Cauchy step | S |
| `curvature_damping` | damping to infinity gives the Gauss-Newton step | D2 |
| `reference_of_the_stop` | the run stops at the first `\|g\| <= tol g0`, for each `g0` | S, B4 |
| `trust_region_keeps_or_descends` | a refused trial keeps `x`, an accepted one lowers `f`, `\|s\| <= r` | P3 |
| `line_search` | the step taken has `f(x1) - f(x0) <= c <g, s>`; where none has, stop or go on | S, B6, D5 |
| `start_base_point` | the first `\|g\|` is `\|P_T w\|` for the frame given | H2, D4 |
| `switch_options` | `k` hits below `tau` in a row make the switch, 0 at once, `tau = 0` never; the forcing after it | S, P2, D3 |
| `TestGradientDescent.one_step` | the Cauchy step; the first loss is `f(x_0)` | |
| `TestGradientDescent.stop` | stops at the first `\|g\| <= tol g0` | |
| `TestGradientDescent.line_search` | as for Newton | S, B6, D5 |
| `TestMCSGD.one_step` | the Cauchy step on a draw, and on the default draw of all samples | |
| `TestMCSGD.flat_draw` | the default draw is `rng.choice(n, b, replace=False)` at scale `n/b` | |
| `TestMCSGD.losses_and_stop` | the losses are the exponential averages, and the run stops at the first that is above the one `lag` before | |
| `TestAdam.steps` | three steps are Adam's recurrence, with and without the cosine | |
| `TestAdam.losses` | `f` on the whole batch every 50 steps | |

### The marks

**W1. The one-step tests start too close to a critical point.** F1 above. It is the only input I found that cannot show a mistake it is there for.

**P1. `test_options` asserts that one step with `switch_k=1` switches.** That is so only if the exact model predicted this step four times better, which depends on the draw. At one of the 20 seeds I tried it was not: there `e_N = 8.9e-9`,
`e_GN = 1.3e-8`, a right answer, and the test fails (`(None, 'countable') != (1, 'countable')`). The cause is a first step along which the term that Gauss-Newton leaves out nearly vanishes. *Remedy:* ask in the test for what the
option says, `switched_at == 1` exactly where the row has `e_N < 0.25 e_GN`; or drop the case, since `test_switch_options` in the other file holds the rule. The writer's report says that an instance of this test was already changed
once for the same reason.

**P2. That a run switches at all, and before it ends,** is asserted in `test_switch` and `test_switch_options`. The docstring of `newton_cg` says that a switch may never fire. It held at all nine sets of seeds. It is what the test needs of its
instance, and I would leave it.

**P3. `test_trust_region_keeps_or_descends` needs both an accepted and a refused trial within 12.** Again a condition on the instance, and it held at nine seeds. But since a refused trial is not measured, `|s| <= r` is checked
on the accepted rows only: a CG that is not told the radius passes (`tr_radius_unread`). The frontend's `test_a_radius_that_binds` has it.

**B1. The movement read off the tensor is the step up to `O(|p|^3)`.** The argument is in `docs/retraction_order.md` and holds here, where no singular value is small. Measured, the error falls as the square of `|p|/|X|`, as it should.

**B2. The factor of Gauss-Newton.** Holds. `GN^{-1}(H - GN)` is similar to a symmetric matrix, so its eigenvalues are real and the error map is their negative. "Below 1 the exact Hessian is positive definite" is right on the manifold;
on the corewise geometries `GN` is singular and it says nothing, and the test there uses a regularizer and asserts positivity.

**B3. `g_{k+1} <= g_k^1.4` for order 1.5.** Holds once `C g_k^{0.1} <= 1`, so it depends on the constant and on `g_0 < 0.1`, which is asserted. Green at nine sets of seeds.

**B4. The zero reference is between 0.05 and 1 times `|A^T y|`.** The upper bound is a theorem (the norm of a projection). The lower one is a number that was found, for a frame that is drawn at random: a projection can be smaller, though in these
dimensions it is very unlikely. `> 0` would say what is true. The reference is nowhere compared with its definition.

**B5. "Below a third".** Not a theorem, but there is room: over six seeds the ratio was at most 0.048.

**B6. A quadratic falls by half of what the slope says at its Newton step.** Holds, and also for an unfinished CG solution, since `<H s, s> = -<g, s>` for each of its iterates. With 0.8 at least two halvings follow, and the inequality is
checked for the step that was taken.

**H1. The dense model** (`units`, `derivative`, `second_derivative`, `tied_directions`, `dense_model`, 49 lines, and `near_critical`, 18) has to be studied to follow the one-step and the rate tests. It is worth it: nearly every test
stands on it. Its one subtle line, that `w` loses its tangent part on the manifold, has its reason beside it. I checked it against finite differences of the dense objective along curves in the cores, with a regularizer, on the four geometries: gradients and
exact Hessians agree to 3e-6 or better. Nothing in the files themselves checks it but the library.

**H2. `norm_at_frame`** spans the tangent space by 60 random vectors. Clear once read.

**R1. `(found.n, found.r, found.N) == ...`** in `test_start_of_ranks_that_are_not_minimal` asserts the stored widths of the result, `N` for the Tucker width on the manifold. A correct implementation may store it wider. The sizes that matter, the ranks, are
asserted in the lines above.

**S.** `test_options` (12 claims) and `test_what_is_printed` are tables of options, and their red lines do name the option. The two `test_line_search`, `test_reference_of_the_stop`, `test_linear_system` and `test_switch_options` are two or three related claims each.
`test_start_base_point` in the frontend is three: the first gradient, the fit, the refusals.

**D, twice.** D1 the one-step test in both files, on different data and step controls: that is right, since each file is of another function. D2 a large damping is Gauss-Newton, in `test_options` and `test_curvature_damping`, the same damping on the same geometry. D3 the switch, in three
tests. D4 the first gradient at a given frame, in both files. D5 the exhausted line search: the backend twice, once for each method, and once more in `test_options`.

**N.** `test_curvature_damping_is_refused` has no docstring; its name says it.

No test asserts equal bits, padding, or agreement with the ragged layer or the older classes. The one wording that is matched is the name of an argument. The caps (30 and 100 iterations) have room: the four runs of `test_finds_a_low_rank_tensor` take 7 to 15 steps.

### Claims I would expect and did not find

- Any number of modes but three (F2); a group of three modes, or two groups (F3).
- A backend run on `UT3ManifoldGeometryOps` from ranks that are not minimal. Its docstring says "The start need not have minimal ranks"; in the frontend the start is reduced first, so nothing tries it.
- The reference that vanishes (data zero): a warning and the start's gradient by default, `ValueError` with `g0_reference='zero'`.
- The other two reasons to stop, `'objective_floor'` and `'trust_region_floor'`, and that the first is reported only after a refusal.
- The refusals of options that have no effect or no meaning: `tr_radius0` with a line search, `on_line_search_failure='accept'` with a trust region, `g0norm_*` not positive, a `switch_*` option without `hessian='switch'`, an unknown word.
- `newton_steps` and `newton_accepted` (F5); `losses` of gradient descent past the first row (F4).
- That `mc_sgd` draws afresh at each step, as a claim: a draw that counts its calls would do.
- `full_weight`, and a batch with a sample stack of two axes that is not made by `chunked`.

### The import of the dense model from the frontend file

It hides nothing in the numbers: the model is plain numpy and shares no code with the library, and I checked it as said above. Three smaller things. A mistake in it would turn both files red or leave both green together. An error on import in the
frontend file takes the backend file with it. And the backend's inputs are made as frontend objects (`UT3Supercores`, `ApplyBatch`) and unpacked by `raw_batch`, so the raw arrays have always passed the frontend's checks first. `test_fits.py` is found because
pytest puts its folder on the path. I agree with the writer: a module of its own beside `_uniform_reference.py` is the better place.

### Lines

| File | Helpers | Tests | |
|---|---|---|---|
| `test_fits.py` | 172 in 21 functions (about 230 with the module docstring, constants and headings) | 376 | of the 172, all but about 25 serve both files |
| `test_backend_fits.py` | 33 | 305 | |

## 4. Time

Seconds on a nearly idle machine (load 2 to 3). At a load of 11 they double.

| Test | Seconds | For what it claims |
|---|---|---|
| frontend `finds_a_low_rank_tensor` | 6.0 | slow: 3.8 of the 6 are the corewise fit in chunks of 10, which on numpy is a Python loop |
| frontend `the_rate_near_a_minimizer` | 3.6 | worth it |
| backend `switch_options` | 3.3 | slow: two full fits for an option |
| backend `the_rate_..._with_shared_factors` | 3.1 | worth it: `shared_gradient_untied` |
| frontend `starts_where_a_singular_value_is_zero` | 2.9 | two fits, each an edge that nothing else has |
| frontend `options` | 2.6 | about a third is the switch and the damping, both held in the backend file |
| backend `one_step` | 2.4 | worth it |
| frontend `start_of_ranks_that_are_not_minimal` | 2.0 | the reduction is held by `TestUniformMinimal`; the fits add that the frontend calls it |
| frontend `one_step` | 1.8 | worth it: the strongest test for its time |
| frontend `regularizer`, `switch`, `start_base_point` | 1.4, 1.2, 1.2 | |

**Cheaper with no claim lost.** The chunks in `finds_a_low_rank_tensor`: the corewise fit takes 3.8 s in chunks of 10, 2.6 s in chunks of 15 and 1.6 s without chunks (measured). The backend's one-step test has a chunked batch on both corewise geometries already, so
the chunks can go here: 2.2 s of the 6. `gtol_rel=1e-6` in place of `1e-9` in the same test leaves the tensor right to 4e-5 or better, against the `1e-3` asked, and saves 0.9 s of what is left (measured: 3.7 to 2.8 s).

**What I would cut first for half the time**, in this order. The seconds are the table's; those marked * are estimates.

1. The chunks and the tolerance, as above: 3 s.
2. The switch: keep `test_switch` (a run, stationarity) and in the backend only the cases `k = 0`, `tau = 0` and the rows of one run; take it out of `test_options`, with P1 and the damping: 3 s*.
3. The corewise half of `start_of_ranks_that_are_not_minimal`: 1 s*.
4. The Gauss-Newton control in the backend's rate test: the frontend's shows that the instance and the measure tell the two apart. 1 s*.
5. The runs of `regularizer` and `start_base_point` from far to convergence: one step with a regularizer and the first gradient at the given frame are held by other tests. 2 s*.

That is about 10 of the 38 seconds that the tests themselves take. Half would need the start from zero, one of the four fits from far or a whole rate test to go, and I would not do that: each is the only place where something is seen.
